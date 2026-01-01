---
title: Notes on Transformer Architecture
tags: machine-learning, deep-learning, transformers
---

# Transformer Architecture

This document contains my notes on the transformer architecture from the "Attention Is All You Need" paper.

## Self-Attention Mechanism

The attention mechanism allows the model to focus on different parts of the input sequence when producing each element of the output sequence. The key innovation is that attention can be computed in parallel, unlike recurrent networks.

The attention function can be described as mapping a query and a set of key-value pairs to an output. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

### Scaled Dot-Product Attention

The attention is calculated as:

Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V

Where:
- Q is the matrix of queries
- K is the matrix of keys
- V is the matrix of values
- d_k is the dimension of the keys

## Multi-Head Attention

Instead of performing a single attention function, multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions.

MultiHead(Q, K, V) = Concat(head_1, ..., head_h)W^O

Where each head is computed as:
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

## Position Encodings

Since the transformer doesn't have recurrence or convolution, it needs a way to use the order of the sequence. Position encodings are added to the input embeddings to give the model information about the relative or absolute position of tokens.

The paper uses sinusoidal position encodings:
- PE(pos, 2i) = sin(pos/10000^(2i/d_model))
- PE(pos, 2i+1) = cos(pos/10000^(2i/d_model))

## Key Takeaways

1. Attention mechanisms can replace recurrence entirely
2. Multi-head attention enables the model to learn different types of relationships
3. Position encodings are essential for sequence understanding
4. The architecture is highly parallelizable, enabling efficient training on GPUs
