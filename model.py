#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
TensorFlow model definitions for IMDB sentiment analysis.
Contains LSTM, GRU, and Transformer models with attention mechanisms.
"""

import tensorflow as tf
from util import MAX_FEATURES, MAX_LENGTH

class AttentionLayer(tf.keras.layers.Layer):
    """
    Custom Attention Layer for LSTM/GRU outputs.
    Implements Bahdanau-style attention mechanism.
    """
    def __init__(self, units, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)
        
    def call(self, inputs):
        # inputs shape: (batch_size, time_steps, features)
        
        # Calculate attention scores
        # Apply W1 to each time step
        score = self.V(tf.nn.tanh(self.W1(inputs)))  # (batch_size, time_steps, 1)
        
        # Calculate attention weights using softmax
        attention_weights = tf.nn.softmax(score, axis=1)  # (batch_size, time_steps, 1)
        
        # Apply attention weights to inputs
        context_vector = attention_weights * inputs  # (batch_size, time_steps, features)
        context_vector = tf.reduce_sum(context_vector, axis=1)  # (batch_size, features)
        
        return context_vector, attention_weights
    
    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config

class MultiHeadSelfAttention(tf.keras.layers.Layer):
    """Multi-head self-attention mechanism for Transformer models."""
    
    def __init__(self, embed_dim, num_heads=4, **kwargs):
        super(MultiHeadSelfAttention, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError("Embedding dimension must be divisible by number of heads")
        self.projection_dim = embed_dim // num_heads
        self.query_dense = tf.keras.layers.Dense(embed_dim)
        self.key_dense = tf.keras.layers.Dense(embed_dim)
        self.value_dense = tf.keras.layers.Dense(embed_dim)
        self.combine_heads = tf.keras.layers.Dense(embed_dim)
    
    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights
    
    def separate_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        attention, weights = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        output = self.combine_heads(concat_attention)
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads
        })
        return config

class TransformerBlock(tf.keras.layers.Layer):
    """Transformer block with multi-head attention and feed-forward network."""
    
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super(TransformerBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        self.att = MultiHeadSelfAttention(embed_dim, num_heads)
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim)
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)
    
    def call(self, inputs, training=None):
        attn_output = self.att(inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "rate": self.rate
        })
        return config

def create_lstm_model(variant=1, regularizer=None, dropout_rate=0.3, recurrent_dropout=0.3):
    """
    Create LSTM model with TRUE attention mechanism.
    
    Args:
        variant (int): 1 for simple, 2 for deeper architecture
        regularizer: Keras regularizer (e.g., tf.keras.regularizers.l2(0.001))
        dropout_rate (float): Dropout rate for regular dropout layers
        recurrent_dropout (float): Dropout rate for recurrent connections
    
    Returns:
        tf.keras.Model: Compiled LSTM model
    """
    
    if variant == 1:  # Simple LSTM Architecture with Attention
        inputs = tf.keras.layers.Input(shape=(MAX_LENGTH,))
        
        # Embedding layer
        x = tf.keras.layers.Embedding(MAX_FEATURES, 128, input_length=MAX_LENGTH)(inputs)
        x = tf.keras.layers.SpatialDropout1D(dropout_rate)(x)
        
        # Bidirectional LSTM with return_sequences=True for attention
        lstm_out = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64, return_sequences=True, dropout=dropout_rate,
                               recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # TRUE Attention mechanism
        attention_layer = AttentionLayer(64)
        context_vector, attention_weights = attention_layer(lstm_out)
        
        # Dense layers
        x = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizer)(context_vector)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs, outputs)
        
    elif variant == 2:  # Deeper LSTM Architecture with Attention
        inputs = tf.keras.layers.Input(shape=(MAX_LENGTH,))
        
        # Embedding layer (larger for deeper model)
        x = tf.keras.layers.Embedding(MAX_FEATURES, 256, input_length=MAX_LENGTH)(inputs)
        x = tf.keras.layers.SpatialDropout1D(dropout_rate)(x)
        
        # First LSTM layer
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(128, return_sequences=True, dropout=dropout_rate,
                               recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # Second LSTM layer (keep return_sequences=True for attention)
        lstm_out = tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64, return_sequences=True, dropout=dropout_rate,
                               recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # TRUE Attention mechanism
        attention_layer = AttentionLayer(128)  # Larger attention units for deeper model
        context_vector, attention_weights = attention_layer(lstm_out)
        
        # Dense layers
        x = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizer)(context_vector)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        x = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizer)(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs, outputs)
    
    else:
        raise ValueError(f"Invalid variant {variant}. Choose 1 or 2.")
    
    return model

def create_gru_model(variant=1, regularizer=None, dropout_rate=0.3, recurrent_dropout=0.3):
    """
    Create GRU model with TRUE attention mechanism.
    
    Args:
        variant (int): 1 for simple, 2 for deeper architecture
        regularizer: Keras regularizer (e.g., tf.keras.regularizers.l2(0.001))
        dropout_rate (float): Dropout rate for regular dropout layers
        recurrent_dropout (float): Dropout rate for recurrent connections
    
    Returns:
        tf.keras.Model: Compiled GRU model
    """
    
    if variant == 1:  # Simple GRU Architecture with Attention
        inputs = tf.keras.layers.Input(shape=(MAX_LENGTH,))
        
        # Embedding layer
        x = tf.keras.layers.Embedding(MAX_FEATURES, 128, input_length=MAX_LENGTH)(inputs)
        x = tf.keras.layers.SpatialDropout1D(dropout_rate)(x)
        
        # Bidirectional GRU with return_sequences=True for attention
        gru_out = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(64, return_sequences=True, dropout=dropout_rate,
                              recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # TRUE Attention mechanism
        attention_layer = AttentionLayer(64)
        context_vector, attention_weights = attention_layer(gru_out)
        
        # Dense layers
        x = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizer)(context_vector)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs, outputs)
        
    elif variant == 2:  # Deeper GRU Architecture with Attention
        inputs = tf.keras.layers.Input(shape=(MAX_LENGTH,))
        
        # Embedding layer
        x = tf.keras.layers.Embedding(MAX_FEATURES, 256, input_length=MAX_LENGTH)(inputs)
        x = tf.keras.layers.SpatialDropout1D(dropout_rate)(x)
        
        # First GRU layer
        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(128, return_sequences=True, dropout=dropout_rate,
                              recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # Second GRU layer
        gru_out = tf.keras.layers.Bidirectional(
            tf.keras.layers.GRU(64, return_sequences=True, dropout=dropout_rate,
                              recurrent_dropout=recurrent_dropout, kernel_regularizer=regularizer)
        )(x)
        
        # TRUE Attention mechanism
        attention_layer = AttentionLayer(128)
        context_vector, attention_weights = attention_layer(gru_out)
        
        # Dense layers
        x = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizer)(context_vector)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        x = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=regularizer)(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        outputs = tf.keras.layers.Dense(1, activation='sigmoid')(x)
        
        model = tf.keras.Model(inputs, outputs)
    
    else:
        raise ValueError(f"Invalid variant {variant}. Choose 1 or 2.")
    
    return model

def create_transformer_model(variant=1, regularizer=None, dropout_rate=0.3):
    """
    Create Transformer model with self-attention mechanism.
    
    Args:
        variant (int): 1 for simple, 2 for deeper architecture
        regularizer: Keras regularizer (e.g., tf.keras.regularizers.l2(0.001))
        dropout_rate (float): Dropout rate
    
    Returns:
        tf.keras.Model: Compiled Transformer model
    """
    
    if variant == 1:  # Simple Transformer
        embedding_dim = 128
        num_heads = 4
        ff_dim = 128
        num_blocks = 1
    elif variant == 2:  # Deeper Transformer
        embedding_dim = 256
        num_heads = 8
        ff_dim = 256
        num_blocks = 2
    else:
        raise ValueError(f"Invalid variant {variant}. Choose 1 or 2.")
    
    inputs = tf.keras.layers.Input(shape=(MAX_LENGTH,))
    embedding_layer = tf.keras.layers.Embedding(MAX_FEATURES, embedding_dim)(inputs)
    
    x = embedding_layer
    for _ in range(num_blocks):
        x = TransformerBlock(embedding_dim, num_heads, ff_dim, dropout_rate)(x)
    
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=regularizer)(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    
    model = tf.keras.Model(inputs, outputs)
    return model

def create_model(model_type, variant=1, regularizer=None, dropout_rate=0.3, recurrent_dropout=0.3):
    """
    Factory function to create any model type.
    
    Args:
        model_type (str): 'lstm', 'gru', or 'transformer'
        variant (int): 1 for simple, 2 for deeper architecture
        regularizer: Keras regularizer
        dropout_rate (float): Dropout rate
        recurrent_dropout (float): Recurrent dropout rate (for LSTM/GRU only)
    
    Returns:
        tf.keras.Model: The requested model
    """
    model_type = model_type.lower()
    
    if model_type == 'lstm':
        return create_lstm_model(variant, regularizer, dropout_rate, recurrent_dropout)
    elif model_type == 'gru':
        return create_gru_model(variant, regularizer, dropout_rate, recurrent_dropout)
    elif model_type == 'transformer':
        return create_transformer_model(variant, regularizer, dropout_rate)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Choose 'lstm', 'gru', or 'transformer'.")

