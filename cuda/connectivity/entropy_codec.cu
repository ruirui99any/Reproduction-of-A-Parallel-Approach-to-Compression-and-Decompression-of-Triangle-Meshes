#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace repro {
namespace {

constexpr std::uint32_t kAcMinLength = 0x01000000u;
constexpr std::uint32_t kAcMaxLength = 0xffffffffu;
constexpr std::uint32_t kDataModelLengthShift = 15u;
constexpr std::uint32_t kDataModelMaxCount = 1u << kDataModelLengthShift;
constexpr std::uint32_t kByteAlphabetSize = 256u;
constexpr std::size_t kDefaultByteBlockSymbols = 1u << 16u;
constexpr std::size_t kDefaultU32BlockValues = 1u << 14u;
constexpr std::uint8_t kFastAcStreamMagic0 = 'F';
constexpr std::uint8_t kFastAcStreamMagic1 = 'A';
constexpr std::uint8_t kFastAcStreamMagic2 = 'C';
constexpr std::uint8_t kFastAcStreamVersion = 1u;

void append_varuint(std::uint64_t value, std::vector<std::uint8_t>& out) {
  while (value >= 0x80u) {
    out.push_back(static_cast<std::uint8_t>((value & 0x7fu) | 0x80u));
    value >>= 7u;
  }
  out.push_back(static_cast<std::uint8_t>(value));
}

std::uint64_t read_varuint(const std::vector<std::uint8_t>& input, std::size_t& cursor) {
  std::uint64_t value = 0;
  int shift = 0;
  while (shift <= 63) {
    if (cursor >= input.size()) {
      throw std::runtime_error("entropy block header ended early");
    }
    const std::uint8_t byte = input[cursor++];
    value |= static_cast<std::uint64_t>(byte & 0x7fu) << shift;
    if ((byte & 0x80u) == 0) {
      return value;
    }
    shift += 7;
  }
  throw std::runtime_error("entropy block header varint is too long");
}

std::uint8_t u32_byte(std::uint32_t value, int byte_index) {
  return static_cast<std::uint8_t>((value >> (24 - 8 * byte_index)) & 0xffu);
}

struct BlockStreamHeader {
  std::size_t block_symbols = 0;
  std::size_t block_count = 0;
};

void append_block_stream_header(std::size_t block_symbols,
                                std::size_t block_count,
                                std::vector<std::uint8_t>& out) {
  out.push_back(kFastAcStreamMagic0);
  out.push_back(kFastAcStreamMagic1);
  out.push_back(kFastAcStreamMagic2);
  out.push_back(kFastAcStreamVersion);
  append_varuint(block_symbols, out);
  append_varuint(block_count, out);
}

BlockStreamHeader read_block_stream_header(const std::vector<std::uint8_t>& input,
                                           std::size_t& cursor) {
  if (input.size() < 4 ||
      input[0] != kFastAcStreamMagic0 ||
      input[1] != kFastAcStreamMagic1 ||
      input[2] != kFastAcStreamMagic2 ||
      input[3] != kFastAcStreamVersion) {
    throw std::runtime_error("invalid FastAC block stream header");
  }
  cursor = 4;
  const std::uint64_t block_symbols = read_varuint(input, cursor);
  const std::uint64_t block_count = read_varuint(input, cursor);
  if (block_symbols == 0) {
    throw std::runtime_error("FastAC block stream has zero block size");
  }
  return BlockStreamHeader{static_cast<std::size_t>(block_symbols),
                           static_cast<std::size_t>(block_count)};
}

class FastAdaptiveDataModel {
 public:
  FastAdaptiveDataModel() {
    set_alphabet(kByteAlphabetSize);
  }

  void reset() {
    total_count_ = 0;
    update_cycle_ = data_symbols_;
    std::fill(symbol_count_.begin(), symbol_count_.end(), 1u);
    update(false);
    symbols_until_update_ = update_cycle_ = (data_symbols_ + 6u) >> 1u;
  }

  void update_after_encode(std::uint32_t symbol) {
    ++symbol_count_[symbol];
    if (--symbols_until_update_ == 0) {
      update(true);
    }
  }

  void update_after_decode(std::uint32_t symbol) {
    ++symbol_count_[symbol];
    if (--symbols_until_update_ == 0) {
      update(false);
    }
  }

  std::uint32_t low(std::uint32_t symbol) const {
    return distribution_[symbol];
  }

  std::uint32_t high(std::uint32_t symbol) const {
    return symbol == last_symbol_ ? (1u << kDataModelLengthShift)
                                  : distribution_[symbol + 1u];
  }

  bool is_last_symbol(std::uint32_t symbol) const {
    return symbol == last_symbol_;
  }

  std::uint32_t decode_symbol(std::uint32_t scaled) const {
    std::uint32_t s = 0;
    std::uint32_t n = data_symbols_;
    if (!decoder_table_.empty()) {
      const std::uint32_t t = scaled >> table_shift_;
      s = decoder_table_[t];
      n = decoder_table_[t + 1u] + 1u;
    }
    while (n > s + 1u) {
      const std::uint32_t m = (s + n) >> 1u;
      if (distribution_[m] > scaled) {
        n = m;
      } else {
        s = m;
      }
    }
    return s;
  }

 private:
  void set_alphabet(std::uint32_t symbols) {
    if (symbols < 2u || symbols > (1u << 11u)) {
      throw std::runtime_error("invalid arithmetic model alphabet size");
    }
    data_symbols_ = symbols;
    last_symbol_ = symbols - 1u;
    distribution_.assign(data_symbols_, 0);
    symbol_count_.assign(data_symbols_, 0);
    if (data_symbols_ > 16u) {
      std::uint32_t table_bits = 3u;
      while (data_symbols_ > (1u << (table_bits + 2u))) {
        ++table_bits;
      }
      table_size_ = 1u << table_bits;
      table_shift_ = kDataModelLengthShift - table_bits;
      decoder_table_.assign(table_size_ + 2u, 0);
    } else {
      table_size_ = 0;
      table_shift_ = 0;
      decoder_table_.clear();
    }
    reset();
  }

  void update(bool from_encoder) {
    if ((total_count_ += update_cycle_) > kDataModelMaxCount) {
      total_count_ = 0;
      for (std::uint32_t& count : symbol_count_) {
        count = (count + 1u) >> 1u;
        total_count_ += count;
      }
    }

    std::uint32_t sum = 0;
    std::uint32_t table_cursor = 0;
    const std::uint32_t scale = 0x80000000u / total_count_;
    if (from_encoder || decoder_table_.empty()) {
      for (std::uint32_t k = 0; k < data_symbols_; ++k) {
        distribution_[k] = (scale * sum) >> (31u - kDataModelLengthShift);
        sum += symbol_count_[k];
      }
    } else {
      for (std::uint32_t k = 0; k < data_symbols_; ++k) {
        distribution_[k] = (scale * sum) >> (31u - kDataModelLengthShift);
        sum += symbol_count_[k];
        const std::uint32_t w = distribution_[k] >> table_shift_;
        while (table_cursor < w) {
          decoder_table_[++table_cursor] = k - 1u;
        }
      }
      decoder_table_[0] = 0;
      while (table_cursor <= table_size_) {
        decoder_table_[++table_cursor] = data_symbols_ - 1u;
      }
    }

    update_cycle_ = (5u * update_cycle_) >> 2u;
    const std::uint32_t max_cycle = (data_symbols_ + 6u) << 3u;
    if (update_cycle_ > max_cycle) {
      update_cycle_ = max_cycle;
    }
    symbols_until_update_ = update_cycle_;
  }

  std::vector<std::uint32_t> distribution_;
  std::vector<std::uint32_t> symbol_count_;
  std::vector<std::uint32_t> decoder_table_;
  std::uint32_t total_count_ = 0;
  std::uint32_t update_cycle_ = 0;
  std::uint32_t symbols_until_update_ = 0;
  std::uint32_t data_symbols_ = 0;
  std::uint32_t last_symbol_ = 0;
  std::uint32_t table_size_ = 0;
  std::uint32_t table_shift_ = 0;
};

class FastArithmeticEncoder {
 public:
  void encode(std::uint8_t symbol, FastAdaptiveDataModel& model) {
    const std::uint32_t init_base = base_;
    const std::uint32_t unit = length_ >> kDataModelLengthShift;
    const std::uint32_t low = model.low(symbol) * unit;
    base_ += low;
    if (model.is_last_symbol(symbol)) {
      length_ -= low;
    } else {
      length_ = model.high(symbol) * unit - low;
    }
    if (init_base > base_) {
      propagate_carry();
    }
    if (length_ < kAcMinLength) {
      renorm_interval();
    }
    model.update_after_encode(symbol);
  }

  std::vector<std::uint8_t> finish() {
    const std::uint32_t init_base = base_;
    if (length_ > 2u * kAcMinLength) {
      base_ += kAcMinLength;
      length_ = kAcMinLength >> 1u;
    } else {
      base_ += kAcMinLength >> 1u;
      length_ = kAcMinLength >> 9u;
    }
    if (init_base > base_) {
      propagate_carry();
    }
    renorm_interval();
    return std::move(buffer_);
  }

 private:
  void propagate_carry() {
    if (buffer_.empty()) {
      return;
    }
    std::size_t pos = buffer_.size() - 1u;
    while (buffer_[pos] == 0xffu) {
      buffer_[pos] = 0;
      if (pos == 0) {
        return;
      }
      --pos;
    }
    ++buffer_[pos];
  }

  void renorm_interval() {
    do {
      buffer_.push_back(static_cast<std::uint8_t>(base_ >> 24u));
      base_ <<= 8u;
      length_ <<= 8u;
    } while (length_ < kAcMinLength);
  }

  std::uint32_t base_ = 0;
  std::uint32_t length_ = kAcMaxLength;
  std::vector<std::uint8_t> buffer_;
};

class FastArithmeticDecoder {
 public:
  explicit FastArithmeticDecoder(const std::vector<std::uint8_t>& input) : input_(input) {
    if (input_.size() < 4) {
      throw std::runtime_error("FastAC block is too short");
    }
    value_ = (static_cast<std::uint32_t>(input_[0]) << 24u) |
             (static_cast<std::uint32_t>(input_[1]) << 16u) |
             (static_cast<std::uint32_t>(input_[2]) << 8u) |
             static_cast<std::uint32_t>(input_[3]);
    cursor_ = 3;
  }

  std::uint8_t decode(FastAdaptiveDataModel& model) {
    const std::uint32_t old_length = length_;
    const std::uint32_t unit = length_ >> kDataModelLengthShift;
    const std::uint32_t scaled = value_ / unit;
    const std::uint32_t symbol = model.decode_symbol(scaled);
    const std::uint32_t low = model.low(symbol) * unit;
    const std::uint32_t high =
        model.is_last_symbol(symbol) ? old_length : model.high(symbol) * unit;
    value_ -= low;
    length_ = high - low;
    if (length_ < kAcMinLength) {
      renorm_interval();
    }
    model.update_after_decode(symbol);
    return static_cast<std::uint8_t>(symbol);
  }

 private:
  void renorm_interval() {
    do {
      const std::uint8_t next = (++cursor_ < input_.size()) ? input_[cursor_] : 0;
      value_ = (value_ << 8u) | static_cast<std::uint32_t>(next);
      length_ <<= 8u;
    } while (length_ < kAcMinLength);
  }

  const std::vector<std::uint8_t>& input_;
  std::size_t cursor_ = 0;
  std::uint32_t value_ = 0;
  std::uint32_t length_ = kAcMaxLength;
};

std::vector<std::uint8_t> encode_byte_block(const std::uint8_t* data, std::size_t count) {
  FastArithmeticEncoder encoder;
  FastAdaptiveDataModel model;
  for (std::size_t i = 0; i < count; ++i) {
    encoder.encode(data[i], model);
  }
  return encoder.finish();
}

std::vector<std::uint8_t> decode_byte_block(const std::uint8_t* data,
                                            std::size_t byte_count,
                                            std::size_t decoded_count) {
  std::vector<std::uint8_t> encoded(data, data + byte_count);
  FastArithmeticDecoder decoder(encoded);
  FastAdaptiveDataModel model;
  std::vector<std::uint8_t> out;
  out.reserve(decoded_count);
  for (std::size_t i = 0; i < decoded_count; ++i) {
    out.push_back(decoder.decode(model));
  }
  return out;
}

std::vector<std::uint8_t> encode_blocks(const std::vector<std::uint8_t>& input,
                                        std::size_t block_symbols) {
  std::vector<std::uint8_t> out;
  const std::size_t block_count =
      input.empty() ? 0 : (input.size() + block_symbols - 1u) / block_symbols;
  append_block_stream_header(block_symbols, block_count, out);
  for (std::size_t block = 0; block < block_count; ++block) {
    const std::size_t begin = block * block_symbols;
    const std::size_t count = std::min(block_symbols, input.size() - begin);
    const std::vector<std::uint8_t> encoded = encode_byte_block(input.data() + begin, count);
    append_varuint(encoded.size(), out);
    out.insert(out.end(), encoded.begin(), encoded.end());
  }
  return out;
}

struct BlockSpan {
  std::size_t encoded_offset = 0;
  std::size_t encoded_size = 0;
  std::size_t decoded_count = 0;
  std::size_t out_offset = 0;
};

std::vector<BlockSpan> collect_block_spans(const std::vector<std::uint8_t>& input,
                                           std::size_t cursor,
                                           const BlockStreamHeader& header,
                                           std::size_t decoded_size) {
  const std::size_t expected_blocks =
      decoded_size == 0 ? 0
                        : (decoded_size + header.block_symbols - 1u) / header.block_symbols;
  if (header.block_count != expected_blocks) {
    throw std::runtime_error("FastAC block count does not match decoded size");
  }
  std::vector<BlockSpan> spans;
  spans.reserve(expected_blocks);
  std::size_t out_offset = 0;
  for (std::size_t block = 0; block < expected_blocks; ++block) {
    const std::size_t encoded_size = static_cast<std::size_t>(read_varuint(input, cursor));
    if (cursor + encoded_size > input.size()) {
      throw std::runtime_error("FastAC block ended early");
    }
    const std::size_t remaining = decoded_size - out_offset;
    const std::size_t decoded_count = std::min(header.block_symbols, remaining);
    spans.push_back(BlockSpan{cursor, encoded_size, decoded_count, out_offset});
    out_offset += decoded_count;
    cursor += encoded_size;
  }
  if (cursor != input.size()) {
    throw std::runtime_error("FastAC stream has trailing data");
  }
  return spans;
}

std::vector<std::uint32_t> decode_u32_block(const std::uint8_t* data,
                                            std::size_t byte_count,
                                            std::size_t decoded_count);

void decode_byte_blocks_parallel(const std::vector<std::uint8_t>& input,
                                 const std::vector<BlockSpan>& spans,
                                 std::uint8_t* out) {
  if (spans.empty()) {
    return;
  }
  const unsigned max_threads =
      std::max(1u, std::min(static_cast<unsigned>(spans.size()),
                            std::thread::hardware_concurrency()));
  std::size_t cursor = 0;
  while (cursor < spans.size()) {
    const std::size_t batch_end = std::min(spans.size(), cursor + max_threads);
    std::vector<std::thread> workers;
    workers.reserve(batch_end - cursor);
    for (std::size_t i = cursor; i < batch_end; ++i) {
      const BlockSpan& span = spans[i];
      workers.emplace_back([&input, &span, out]() {
        const std::vector<std::uint8_t> decoded =
            decode_byte_block(input.data() + span.encoded_offset, span.encoded_size,
                              span.decoded_count);
        std::copy(decoded.begin(), decoded.end(), out + span.out_offset);
      });
    }
    for (std::thread& worker : workers) {
      worker.join();
    }
    cursor = batch_end;
  }
}

void decode_u32_blocks_parallel(const std::vector<std::uint8_t>& input,
                                const std::vector<BlockSpan>& spans,
                                std::uint32_t* out) {
  if (spans.empty()) {
    return;
  }
  const unsigned max_threads =
      std::max(1u, std::min(static_cast<unsigned>(spans.size()),
                            std::thread::hardware_concurrency()));
  std::size_t cursor = 0;
  while (cursor < spans.size()) {
    const std::size_t batch_end = std::min(spans.size(), cursor + max_threads);
    std::vector<std::thread> workers;
    workers.reserve(batch_end - cursor);
    for (std::size_t i = cursor; i < batch_end; ++i) {
      const BlockSpan& span = spans[i];
      workers.emplace_back([&input, &span, out]() {
        const std::vector<std::uint32_t> decoded =
            decode_u32_block(input.data() + span.encoded_offset, span.encoded_size,
                             span.decoded_count);
        std::copy(decoded.begin(), decoded.end(), out + span.out_offset);
      });
    }
    for (std::thread& worker : workers) {
      worker.join();
    }
    cursor = batch_end;
  }
}

std::vector<std::uint8_t> decode_blocks(const std::vector<std::uint8_t>& input,
                                        std::size_t decoded_size) {
  std::size_t cursor = 0;
  const BlockStreamHeader header = read_block_stream_header(input, cursor);
  const std::vector<BlockSpan> spans =
      collect_block_spans(input, cursor, header, decoded_size);
  std::vector<std::uint8_t> out(decoded_size, 0);
  decode_byte_blocks_parallel(input, spans, out.data());
  return out;
}

std::vector<std::uint8_t> encode_u32_block(const std::uint32_t* data, std::size_t count) {
  FastArithmeticEncoder encoder;
  std::vector<FastAdaptiveDataModel> models(5);
  for (std::size_t i = 0; i < count; ++i) {
    bool nonzero_seen = false;
    for (int byte_index = 0; byte_index < 4; ++byte_index) {
      const std::uint8_t symbol = u32_byte(data[i], byte_index);
      const int context = nonzero_seen ? 4 : byte_index;
      encoder.encode(symbol, models[static_cast<std::size_t>(context)]);
      if (symbol != 0) {
        nonzero_seen = true;
      }
    }
  }
  return encoder.finish();
}

std::vector<std::uint32_t> decode_u32_block(const std::uint8_t* data,
                                            std::size_t byte_count,
                                            std::size_t decoded_count) {
  std::vector<std::uint8_t> encoded(data, data + byte_count);
  FastArithmeticDecoder decoder(encoded);
  std::vector<FastAdaptiveDataModel> models(5);
  std::vector<std::uint32_t> out;
  out.reserve(decoded_count);
  for (std::size_t i = 0; i < decoded_count; ++i) {
    std::uint32_t value = 0;
    bool nonzero_seen = false;
    for (int byte_index = 0; byte_index < 4; ++byte_index) {
      const int context = nonzero_seen ? 4 : byte_index;
      const std::uint8_t symbol = decoder.decode(models[static_cast<std::size_t>(context)]);
      value = (value << 8u) | static_cast<std::uint32_t>(symbol);
      if (symbol != 0) {
        nonzero_seen = true;
      }
    }
    out.push_back(value);
  }
  return out;
}

}  // namespace

std::vector<std::uint8_t> arithmetic_encode_bytes(const std::vector<std::uint8_t>& input) {
  return encode_blocks(input, kDefaultByteBlockSymbols);
}

std::vector<std::uint8_t> arithmetic_decode_bytes(const std::vector<std::uint8_t>& input,
                                                  std::size_t decoded_size) {
  return decode_blocks(input, decoded_size);
}

std::vector<std::uint8_t> arithmetic_encode_u32_stream(const std::vector<std::uint32_t>& input) {
  std::vector<std::uint8_t> out;
  const std::size_t block_count =
      input.empty() ? 0 : (input.size() + kDefaultU32BlockValues - 1u) / kDefaultU32BlockValues;
  append_block_stream_header(kDefaultU32BlockValues, block_count, out);
  for (std::size_t block = 0; block < block_count; ++block) {
    const std::size_t begin = block * kDefaultU32BlockValues;
    const std::size_t count = std::min(kDefaultU32BlockValues, input.size() - begin);
    const std::vector<std::uint8_t> encoded = encode_u32_block(input.data() + begin, count);
    append_varuint(encoded.size(), out);
    out.insert(out.end(), encoded.begin(), encoded.end());
  }
  return out;
}

std::vector<std::uint32_t> arithmetic_decode_u32_stream(const std::vector<std::uint8_t>& input,
                                                        std::size_t decoded_count) {
  std::size_t cursor = 0;
  const BlockStreamHeader header = read_block_stream_header(input, cursor);
  const std::vector<BlockSpan> spans =
      collect_block_spans(input, cursor, header, decoded_count);
  std::vector<std::uint32_t> out(decoded_count, 0);
  decode_u32_blocks_parallel(input, spans, out.data());
  return out;
}

}  // namespace repro
