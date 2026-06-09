"""
Text generation using a Recurrent Neural Network (LSTM).
"""

import argparse
import os
import random
import time
import jieba
import numpy as np
import tensorflow as tf
from scipy import sparse
import gc
import warnings

# 忽略NumPy的FutureWarning
warnings.filterwarnings('ignore', category=FutureWarning)

# TensorFlow版本兼容性检查
TF_VERSION = tf.__version__
print(f"TensorFlow版本: {TF_VERSION}")

# 根据TensorFlow版本选择兼容的API
if TF_VERSION.startswith('2.'):
    # TensorFlow 2.x
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.models import Sequential
    tf.compat.v1.disable_eager_execution()
    tf.compat.v1.disable_v2_behavior()
    print("使用TensorFlow 2.x兼容模式")
else:
    # TensorFlow 1.x
    print("使用TensorFlow 1.x模式")

class ModelNetwork:
    """
    RNN with num_layers LSTM layers and a fully-connected output layer
    The network allows for a dynamic number of iterations, depending on the
    inputs it receives.

       out   (fc layer; out_size)
        ^
       lstm
        ^
       lstm  (lstm size)
        ^
        in   (in_size)
    """
    def __init__(self, in_size, lstm_size, num_layers, out_size, session,
                 learning_rate=0.003, name="rnn"):
        self.scope = name
        self.in_size = in_size
        self.lstm_size = lstm_size
        self.num_layers = num_layers
        self.out_size = out_size
        self.session = session
        self.learning_rate = tf.constant(learning_rate)
        # Last state of LSTM, used when running the network in TEST mode
        # 使用tuple格式存储LSTM状态
        self.lstm_last_state = tuple(
            (np.zeros((self.lstm_size,)), np.zeros((self.lstm_size,)))
            for _ in range(self.num_layers)
        )
        with tf.variable_scope(self.scope):
            # (batch_size, timesteps, in_size)
            self.xinput = tf.placeholder(
                tf.float32,
                shape=(None, None, self.in_size),
                name="xinput"
            )
            # 更新LSTM初始化值的形状以匹配tuple格式
            self.lstm_init_value = tf.placeholder(
                tf.float32,
                shape=(None, self.num_layers, 2, self.lstm_size),
                name="lstm_init_value"
            )
            # LSTM - 使用state_is_tuple=True
            try:
                # 尝试使用tf.contrib.rnn（TensorFlow 1.x）
                self.lstm_cells = [
                    tf.contrib.rnn.BasicLSTMCell(
                        self.lstm_size,
                        forget_bias=1.0,
                        state_is_tuple=True
                    ) for i in range(self.num_layers)
                ]
                self.lstm = tf.contrib.rnn.MultiRNNCell(
                    self.lstm_cells,
                    state_is_tuple=True
                )
            except AttributeError:
                # 如果tf.contrib不可用，使用tf.keras（TensorFlow 2.x）
                print("使用tf.keras LSTM层")
                self.lstm_cells = [
                    tf.keras.layers.LSTMCell(
                        self.lstm_size,
                        recurrent_activation='sigmoid',
                        unit_forget_bias=True
                    ) for i in range(self.num_layers)
                ]
                self.lstm = tf.keras.layers.StackedRNNCells(
                    self.lstm_cells
                )
            
            # 重塑初始化状态以匹配MultiRNNCell期望的格式
            lstm_init_reshaped = []
            for i in range(self.num_layers):
                c = self.lstm_init_value[:, i, 0, :]  # cell state
                h = self.lstm_init_value[:, i, 1, :]  # hidden state
                try:
                    lstm_init_reshaped.append(tf.contrib.rnn.LSTMStateTuple(c, h))
                except AttributeError:
                    lstm_init_reshaped.append([c, h])
            
            # Iteratively compute output of recurrent network
            outputs, self.lstm_new_state = tf.nn.dynamic_rnn(
                self.lstm,
                self.xinput,
                initial_state=tuple(lstm_init_reshaped),
                dtype=tf.float32
            )
            # Linear activation (FC layer on top of the LSTM net)
            self.rnn_out_W = tf.Variable(
                tf.random_normal(
                    (self.lstm_size, self.out_size),
                    stddev=0.01
                )
            )
            self.rnn_out_B = tf.Variable(
                tf.random_normal(
                    (self.out_size,), stddev=0.01
                )
            )
            outputs_reshaped = tf.reshape(outputs, [-1, self.lstm_size])
            network_output = tf.matmul(
                outputs_reshaped,
                self.rnn_out_W
            ) + self.rnn_out_B
            batch_time_shape = tf.shape(outputs)
            self.final_outputs = tf.reshape(
                tf.nn.softmax(network_output),
                (batch_time_shape[0], batch_time_shape[1], self.out_size)
            )
            # Training: provide target outputs for supervised training.
            self.y_batch = tf.placeholder(
                tf.float32,
                (None, None, self.out_size)
            )
            y_batch_long = tf.reshape(self.y_batch, [-1, self.out_size])
            self.cost = tf.reduce_mean(
                tf.nn.softmax_cross_entropy_with_logits(
                    logits=network_output,
                    labels=y_batch_long
                )
            )
            self.train_op = tf.train.RMSPropOptimizer(
                self.learning_rate,
                0.9
            ).minimize(self.cost)

    # Input: X is a single element, not a list!
    def run_step(self, x, init_zero_state=True):
        # Reset the initial state of the network.
        if init_zero_state:
            init_value = np.zeros((1, self.num_layers, 2, self.lstm_size))
        else:
            # 将tuple格式的状态转换为placeholder期望的格式
            init_value = np.zeros((1, self.num_layers, 2, self.lstm_size))
            for i in range(self.num_layers):
                init_value[0, i, 0, :] = self.lstm_last_state[i][0]  # cell state
                init_value[0, i, 1, :] = self.lstm_last_state[i][1]  # hidden state
        
        out, next_lstm_state = self.session.run(
            [self.final_outputs, self.lstm_new_state],
            feed_dict={
                self.xinput: [x],
                self.lstm_init_value: init_value
            }
        )
        self.lstm_last_state = next_lstm_state
        return out[0][0]

    # xbatch must be (batch_size, timesteps, input_size)
    # ybatch must be (batch_size, timesteps, output_size)
    def train_batch(self, xbatch, ybatch):
        init_value = np.zeros(
            (xbatch.shape[0], self.num_layers, 2, self.lstm_size)
        )
        cost, _ = self.session.run(
            [self.cost, self.train_op],
            feed_dict={
                self.xinput: xbatch,
                self.y_batch: ybatch,
                self.lstm_init_value: init_value
            }
        )
        return cost


def embed_to_vocab(data_, vocab):
    """
    Embed string to character-arrays -- it generates an array len(data)
    x len(vocab).

    Vocab is a list of elements.
    """
    data = np.zeros((len(data_), len(vocab)))
    cnt = 0
    for s in data_:
        v = [0.0] * len(vocab)
        v[vocab.index(s)] = 1.0
        data[cnt, :] = v
        cnt += 1
    return data


def embed_to_vocab_sparse(data_, vocab):
    """
    Embed data to sparse one-hot matrix for memory efficiency
    """
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    rows = []
    cols = []

    for i, word in enumerate(data_):
        rows.append(i)
        cols.append(word_to_idx[word])

    # Create sparse matrix (CSR format)
    data = np.ones(len(rows))
    return sparse.csr_matrix((data, (rows, cols)), shape=(len(data_), len(vocab)))


def decode_embed(array, vocab):
    return vocab[array.index(1)]


def load_data(input, batch_size=64, seq_length=100, use_sparse=False):
    try:
        with open(input, 'r', encoding='utf-8', errors='ignore') as f:
            data_ = f.read()
        print("文件读取成功")
    except UnicodeDecodeError as e:
        print(f"文件读取错误: {e}")
        raise

    # Use jieba for Chinese word segmentation
    words = jieba.lcut(data_)

    # Build vocabulary
    vocab = sorted(list(set(words)))
    vocab_size = len(vocab)

    print(f"数据加载完成: {len(words)} 词元, 词汇表大小: {vocab_size}")

    # Return vocabulary and a generator function
    return vocab, lambda: generate_batches(words, vocab, batch_size, seq_length, use_sparse)

def generate_batches(words, vocab, batch_size, seq_length, use_sparse=False):
    """Generate batches of data for training"""
    word_to_idx = {w: i for i, w in enumerate(vocab)}
    vocab_size = len(vocab)

    # Calculate the number of batches
    total_batches = (len(words) - 1) // (batch_size * seq_length)
    print(f"每轮训练的批次数量: {total_batches}")

    for batch_idx in range(total_batches):
        # Initialize input and target batches
        x_batch = np.zeros((batch_size, seq_length, vocab_size))
        y_batch = np.zeros((batch_size, seq_length, vocab_size))

        for i in range(batch_size):
            # Calculate the start index for this sequence
            start_idx = batch_idx * batch_size * seq_length + i * seq_length

            # Fill the input and target sequences
            for j in range(seq_length):
                if start_idx + j < len(words) - 1:
                    x_batch[i, j, word_to_idx[words[start_idx + j]]] = 1.0
                    y_batch[i, j, word_to_idx[words[start_idx + j + 1]]] = 1.0

        yield x_batch, y_batch

        # Free up memory
        del x_batch, y_batch
        gc.collect()


def check_restore_parameters(sess, saver, ckpt_file):
    """ Restore the previously trained parameters if there are any. """
    ckpt = tf.train.get_checkpoint_state(os.path.dirname(ckpt_file))
    if ckpt and ckpt.model_checkpoint_path:
        try:
            saver.restore(sess, ckpt.model_checkpoint_path)
            print(f"成功加载检查点: {ckpt.model_checkpoint_path}")
            return True
        except (tf.errors.InvalidArgumentError, ValueError) as e:
            print(f"无法加载检查点: {e}")
            print("将从头开始训练新模型...")
            return False
    else:
        print("未找到检查点，将从头开始训练新模型...")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_file",
        type=str,
        default="data/shakespeare.txt",
        help="Text file to load."
    )
    parser.add_argument(
        "--test_prefix",
        type=str,
        default="The ",
        help="Test text prefix to generate text."
    )
    parser.add_argument(
        "--ckpt_file",
        type=str,
        default="saved/model.ckpt",
        help="Model checkpoint file to load."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="talk",
        choices=set(("talk", "train")),
        help="Execution mode: talk or train."
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="恢复训练（仅在训练模式下有效）"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="训练批次大小"
    )
    parser.add_argument(
        "--seq_length",
        type=int,
        default=100,
        help="序列长度"
    )
    parser.add_argument(
        "--sparse",
        action="store_true",
        help="使用稀疏编码以节省内存"
    )
    args = parser.parse_args()

    ckpt_file = args.ckpt_file
    TEST_PREFIX = args.test_prefix

    # Load the data with batch generator
    vocab, data_generator = load_data(
        args.input_file,
        batch_size=args.batch_size,
        seq_length=args.seq_length,
        use_sparse=args.sparse
    )
    vocab_size = len(vocab)

    in_size = out_size = vocab_size
    lstm_size = 256
    num_layers = 2
    batch_size = args.batch_size
    time_steps = args.seq_length

    NUM_EPOCHS = 100  # Number of training epochs

    # Initialize the network
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    sess = tf.InteractiveSession(config=config)
    net = ModelNetwork(
        in_size=in_size,
        lstm_size=lstm_size,
        num_layers=num_layers,
        out_size=out_size,
        session=sess,
        learning_rate=0.003,
        name="char_rnn_network"
    )
    sess.run(tf.global_variables_initializer())
    saver = tf.train.Saver(tf.global_variables())

    # 1) TRAIN THE NETWORK
    if args.mode == "train":
        if args.restore:
            check_restore_parameters(sess, saver, ckpt_file)

        print(f"开始训练: {args.input_file}")
        print(f"词汇表大小: {vocab_size}")
        print(f"批次大小: {batch_size}, 序列长度: {time_steps}")

        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
            last_time = time.time()
            epoch_loss = 0
            batches_per_epoch = 0

            for xbatch, ybatch in data_generator():
                cst = net.train_batch(xbatch, ybatch)
                epoch_loss += cst
                batches_per_epoch += 1

                if batches_per_epoch % 100 == 0:
                    new_time = time.time()
                    diff = new_time - last_time
                    last_time = new_time
                    avg_loss = epoch_loss / batches_per_epoch
                    print(f"Batch: {batches_per_epoch}  Loss: {avg_loss:.4f}  Speed: {100/diff:.2f} batches/s")
                    saver.save(sess, ckpt_file)

            # Save after each epoch
            saver.save(sess, ckpt_file)
            avg_loss = epoch_loss / batches_per_epoch
            print(f"Epoch {epoch+1} 完成. 平均损失: {avg_loss:.4f}")

    # 2) GENERATE TEXT USING THE TRAINED NETWORK
    elif args.mode == "talk":
        if not check_restore_parameters(sess, saver, ckpt_file):
            print("无法加载模型，生成文本需要有效模型。")
            return

        print(f"使用词汇表大小: {vocab_size}")

        # Process test prefix with jieba
        prefix_words = jieba.lcut(TEST_PREFIX)
        print(f"测试前缀: {TEST_PREFIX}")
        print(f"分词后: {prefix_words}")

        # Initialize LSTM state and process prefix
        for i in range(len(prefix_words)):
            if prefix_words[i] in vocab:
                out = net.run_step(embed_to_vocab([prefix_words[i]], vocab), i == 0)
            else:
                print(f"警告: 前缀词 '{prefix_words[i]}' 不在词汇表中，跳过...")

        # Generate text
        print("\n生成的文本:")
        gen_str = TEST_PREFIX
        for i in range(500):  # Generate 500 characters
            # Sample next element from the probability distribution
            element_idx = np.random.choice(range(len(vocab)), p=out)
            next_word = vocab[element_idx]
            gen_str += next_word

            # Update LSTM state with the new word
            out = net.run_step(embed_to_vocab([next_word], vocab), False)

            # Print progress
            if (i+1) % 100 == 0:
                print(f"已生成 {i+1} 词元...")

        print("\n" + gen_str)


if __name__ == "__main__":
    main()