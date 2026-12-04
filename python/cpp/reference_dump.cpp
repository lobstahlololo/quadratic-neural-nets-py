// Reference dumper for the Python port.
//
// Builds the quadratic transformer from documentation/example_transformer.cpp,
// initialises it with the C++ xavier initialisation, runs ONE forward pass over
// one batch of windows and writes every layer output to disk, together with the
// flat weight buffer and the tokenised batch. `python/check_equivalence.py`
// loads those files into the PyTorch port and compares stage by stage.
//
// usage: reference_dump <out_dir> <corpus> <vocab_target> <emb> <ff> <blocks>
//                       <heads> <seq> <batch>
//
// Build (from the repository root, add -DQQ_BLAS_GENERIC when cblas.h exists):
//   g++ -O2 -std=c++17 -DTRAINING_ON -static-libstdc++ -static-libgcc \
//       python/cpp/reference_dump.cpp model/network.cpp math/math.cpp -I. \
//       -o python/build/reference_dump
// (`python/check_equivalence.py` run from the repository root does this.)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "../../model/network.h"
#include "../../math/math.h"
#include "../../boilerplate/activations.h"
#include "../../boilerplate/inference.h"
#include "../../boilerplate/layers.h"
#include "../../boilerplate/losses.h"
#include "../../boilerplate/tokenizers.h"
#include "../../boilerplate/weight_inits.h"

namespace {

void write_raw(const std::string &path, const void *data, std::size_t bytes)
{
	std::ofstream out(path, std::ios::binary);
	if (!out)
		throw std::runtime_error("cannot write " + path);
	out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(bytes));
}

std::string read_file(const std::string &path)
{
	std::ifstream in(path, std::ios::binary);
	if (!in)
		throw std::runtime_error("cannot read " + path);
	in.seekg(0, std::ios::end);
	const std::streamoff size = in.tellg();
	in.seekg(0, std::ios::beg);
	std::string data;
	if (size > 0)
	{
		data.resize(static_cast<std::size_t>(size));
		in.read(&data[0], size);
	}
	return data;
}

void note(const char *message)
{
	std::cerr << "[reference_dump] " << message << std::endl;
}

std::string dump_path(const std::string &dir, int index)
{
	char name[64];
	std::snprintf(name, sizeof(name), "/layer_%02d.bin", index);
	return dir + std::string(name);
}

int layer_output(const std::variant<Layer, ParametricLayer> &layer)
{
	return std::visit([](const auto &actual) { return static_cast<int>(actual.output); }, layer);
}

LayerArgs NormLayerArgs(int dimension)
{
	LayerArgs args;
	args.layer_size = dimension;
	args.kind = Quadratic;
	args.hooks = {LearnableLayerNorm(args)};
	args.hook_gradients = {LearnableLayerNormDerivative(args)};
	return args;
}

} // namespace

int main(int argc, char **argv)
{
	note("start");
	if (argc < 10)
	{
		std::cerr << "usage: " << argv[0]
				  << " <out_dir> <corpus> <vocab_target> <emb> <ff> <blocks> <heads> <seq> <batch>\n";
		return 2;
	}

	const std::string out_dir = argv[1];
	const std::string corpus = argv[2];
	const int vocabulary_target = std::atoi(argv[3]);
	const int embedding_dimension = std::atoi(argv[4]);
	const int feedforward_dimension = std::atoi(argv[5]);
	const int transformer_layers = std::atoi(argv[6]);
	const int attention_heads = std::atoi(argv[7]);
	const int maximum_sequence_length = std::atoi(argv[8]);
	const int rows_per_batch = std::atoi(argv[9]);

	batch_size = rows_per_batch;

	const std::string text = read_file(corpus);
	std::vector<char> text_chars(text.begin(), text.end());
	note("corpus read");

	std::unordered_map<std::string, int> vocabulary;
	train_bpe_vocabulary(text_chars, vocabulary, vocabulary_target);
	const int vocabulary_size = static_cast<int>(vocabulary.size());
	note("vocabulary trained");

	std::vector<int> token_ids;
	bpe_tokenize(text, vocabulary, token_ids);
	note("corpus tokenised");

	const int stride = maximum_sequence_length / 2;
	std::vector<float> batch_inputs;
	std::vector<int> correct_indices;
	int windows = 0;
	for (std::size_t position = 0;
		 position + maximum_sequence_length < token_ids.size() && windows < rows_per_batch;
		 position += stride)
	{
		for (int step = 0; step < maximum_sequence_length; ++step)
		{
			batch_inputs.push_back(static_cast<float>(token_ids[position + step]));
			correct_indices.push_back(token_ids[position + step + 1]);
		}
		++windows;
	}
	if (windows < rows_per_batch)
		throw std::runtime_error("corpus too small for the requested batch");

	const int total_rows = rows_per_batch * maximum_sequence_length;

	std::vector<LayerArgs> architecture;
	architecture.push_back(EmbeddingLayer(vocabulary_size, embedding_dimension));
	for (int layer = 0; layer < transformer_layers; ++layer)
	{
		architecture.push_back(NormLayerArgs(embedding_dimension));
		for (int head = 0; head < attention_heads; ++head)
			architecture.push_back(AttentionLayer(embedding_dimension, maximum_sequence_length));
		architecture.push_back(NormLayerArgs(embedding_dimension));
		architecture.push_back(FeedForwardLayer(embedding_dimension, feedforward_dimension, ReLuHook, ReLuGradHook));
		architecture.push_back(FeedForwardLayer(feedforward_dimension, embedding_dimension,
											   std::vector<HookFunc>{}, std::vector<HookDerivative>{}));
	}
	architecture.push_back(NormLayerArgs(embedding_dimension));

	LayerArgs output_layer;
	output_layer.layer_size = vocabulary_size;
	output_layer.kind = Quadratic;
	output_layer.hooks = {Softmax};
	output_layer.hook_gradients = {SoftmaxForCrossEntropyLossDerivative};
	architecture.push_back(output_layer);

	note("architecture described");
	setupNeuralNetwork(architecture, "", xavier_initialisation, maximum_sequence_length);
	note("network initialised");
	save_weights(out_dir + "/weights.bin");
	note("weights written");

	// one forward pass, dumping every layer output
	std::vector<int> sequence_lengths(batch_size, maximum_sequence_length);
	float *pointer = batch_inputs.data();
	int layer_count = 0;
	for (auto &layer : layers)
	{
		if (auto *actual = std::get_if<Layer>(&layer))
			pointer = actual->forward(pointer, batch_size, sequence_lengths);
		else
			pointer = std::get<ParametricLayer>(layer).forward(pointer, batch_size, sequence_lengths);

		const int output = layer_output(layer);
		write_raw(dump_path(out_dir, layer_count), pointer, sizeof(float) * output * total_rows);
		std::cerr << "[reference_dump] layer " << layer_count << " output " << output << std::endl;
		++layer_count;
	}

	double loss = 0.0;
	for (int row = 0; row < total_rows; ++row)
		loss += -std::log(static_cast<double>(pointer[row * vocabulary_size + correct_indices[row]]) + 1e-7);
	loss /= total_rows;

	// vocabulary: count, then (length, bytes, id) per token
	{
		std::vector<int32_t> lengths(static_cast<std::size_t>(vocabulary_size), 0);
		std::vector<int> ids(static_cast<std::size_t>(vocabulary_size), -1);
		std::vector<std::string> tokens(static_cast<std::size_t>(vocabulary_size));
		for (const auto &entry : vocabulary)
		{
			tokens[entry.second] = entry.first;
			ids[entry.second] = entry.second;
		}
		std::ofstream vocab(out_dir + "/vocab.bin", std::ios::binary);
		if (!vocab)
			throw std::runtime_error("cannot write vocab.bin");
		int32_t count = vocabulary_size;
		vocab.write(reinterpret_cast<const char *>(&count), sizeof(count));
		for (int id = 0; id < vocabulary_size; ++id)
		{
			int32_t length = static_cast<int32_t>(tokens[id].size());
			vocab.write(reinterpret_cast<const char *>(&length), sizeof(length));
			vocab.write(tokens[id].data(), length);
			vocab.write(reinterpret_cast<const char *>(&ids[id]), sizeof(ids[id]));
		}
	}

	std::vector<int32_t> inputs(total_rows);
	for (int i = 0; i < total_rows; ++i)
		inputs[i] = static_cast<int32_t>(batch_inputs[i]);
	write_raw(out_dir + "/tokens.bin", inputs.data(), sizeof(int32_t) * inputs.size());

	std::vector<int32_t> targets(total_rows);
	for (int i = 0; i < total_rows; ++i)
		targets[i] = static_cast<int32_t>(correct_indices[i]);
	write_raw(out_dir + "/targets.bin", targets.data(), sizeof(int32_t) * targets.size());

	std::ofstream meta(out_dir + "/meta.txt");
	meta << "vocabulary_size " << vocabulary_size << "\n"
		 << "embedding_dimension " << embedding_dimension << "\n"
		 << "feedforward_dimension " << feedforward_dimension << "\n"
		 << "transformer_layers " << transformer_layers << "\n"
		 << "attention_heads " << attention_heads << "\n"
		 << "sequence_length " << maximum_sequence_length << "\n"
		 << "batch_size " << rows_per_batch << "\n"
		 << "stride " << stride << "\n"
		 << "total_rows " << total_rows << "\n"
		 << "layer_count " << layer_count << "\n"
		 << "parameters " << network_size << "\n"
		 << "token_count " << token_ids.size() << "\n"
		 << "loss " << loss << "\n";

	std::cout << "dumped " << layer_count << " layers, " << network_size << " parameters, loss " << loss << "\n";
	return 0;
}
