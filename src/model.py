# src/model.py

import tensorflow as tf
from tensorflow.keras.layers import Layer

class SP_LSTM_Cell(Layer):
    def __init__(self, units, input_dim, **kwargs):
        self.units = units
        self.input_dim = input_dim
        self.state_size = [units, units]
        super(SP_LSTM_Cell, self).__init__(**kwargs)

    def build(self, input_shape):
        num_units = self.units
        self.Wu = self.add_weight(shape=(self.input_dim + num_units, self.units), initializer='glorot_uniform', name='Wu')
        self.bu = self.add_weight(shape=(self.units,), initializer='zeros', name='bu')
        self.Wf = self.add_weight(shape=(self.input_dim + num_units, self.units), initializer='glorot_uniform', name='Wf')
        self.bf = self.add_weight(shape=(self.units,), initializer='zeros', name='bf')
        self.Wc = self.add_weight(shape=(self.input_dim + num_units, self.units), initializer='glorot_uniform', name='Wc')
        self.bc = self.add_weight(shape=(self.units,), initializer='zeros', name='bc')
        self.Wo = self.add_weight(shape=(self.input_dim + num_units, self.units), initializer='glorot_uniform', name='Wo')
        self.bo = self.add_weight(shape=(self.units,), initializer='zeros', name='bo')
        super(SP_LSTM_Cell, self).build(input_shape)

    def call(self, inputs, states):
        h_prev, c_prev = states
        x = tf.concat([inputs, h_prev], axis=1)
        u = tf.sigmoid(tf.matmul(x, self.Wu) + self.bu)
        f = tf.sigmoid(tf.matmul(x, self.Wf) + self.bf)
        c_tilde = tf.tanh(tf.matmul(x, self.Wc) + self.bc)
        c = u * c_tilde + f * c_prev
        o = tf.sigmoid(tf.matmul(x, self.Wo) + self.bo)
        h = o * tf.tanh(c)
        return h, [h, c]

class SP_LSTM(Layer):
    def __init__(self, units, input_dim, return_sequences=False, **kwargs):
        self.units = units
        self.input_dim = input_dim
        self.return_sequences = return_sequences
        self.cell = SP_LSTM_Cell(units, input_dim)
        super(SP_LSTM, self).__init__(**kwargs)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        h_prev = tf.zeros((batch_size, self.units))
        c_prev = tf.zeros((batch_size, self.units))
        outputs = []

        for t in range(inputs.shape[1]):
            output, [h_prev, c_prev] = self.cell(inputs[:, t, :], [h_prev, c_prev])
            outputs.append(output)

        if self.return_sequences:
            return tf.stack(outputs, axis=1)
        else:
            return outputs[-1]

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'units': self.units,
            'input_dim': self.input_dim,
            'return_sequences': self.return_sequences,
        })
        return config