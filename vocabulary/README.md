# Vocabulary appendix

[Project](../README.md) · [Study dialogue](../conversations/README.md) · [Source data](terms.json)

Choose a topic or use the alphabetical index. Each topic links back to the lesson where the terms appear.

- [Parameters and optimization](#learning)
- [Inductive bias and generalization](#generalization)
- [Language modeling and sequence order](#language)
- [Recurrent models and sequence generation](#recurrent-models)
- [Attention in a recurrent decoder](#recurrent-attention)
- [LSTM memory and gates](#lstm-gates)
- [Batching and inference performance](#inference-batching)
- [Tensor operations in recurrent cells](#tensor-operations)
- [GRU reset and update gates](#gru-gates)
- [Recurrent models, representation and training](#rnn-equivalence)
- [Differentiating a GRU](#differentiating-gru)
- [Gradients through time](#recurrent-gradients)

## Alphabetical index

- [Activation saturation](#activation-saturation)
- [Additive attention (Bahdanau attention)](#additive-attention)
- [Alignment score](#alignment-score)
- [Attention weight](#attention-weight)
- [Automatic differentiation](#automatic-differentiation)
- [Backpropagation through time (BPTT)](#bptt)
- [Batch size](#batch-size)
- [Beginning-of-sequence token (BOS)](#bos-token)
- [Broadcasting](#broadcasting)
- [Candidate state](#candidate)
- [Cell state](#cell-state)
- [Chain rule](#chain-rule)
- [Concatenation](#concatenation)
- [Context vector](#attention-context-vector)
- [Convex combination](#convex-combination)
- [Coupled input and forget gate (CIFG)](#cifg)
- [Direct memory path](#direct-memory-path)
- [Element-wise operation](#elementwise-operation)
- [Embedding](#embedding)
- [Encoder–decoder](#encoder-decoder)
- [Equivariance](#equivariance)
- [Exploding gradient](#exploding-gradient)
- [Expressive power](#expressive-power)
- [Fixed-length bottleneck](#fixed-length-bottleneck)
- [Forget gate](#forget-gate)
- [Gated recurrent unit (GRU)](#gru)
- [Generalization](#model-generalization)
- [Gradient](#gradient)
- [Gradient accumulation](#gradient-accumulation)
- [Greedy decoding](#greedy-decoding)
- [Hidden state](#hidden-state)
- [Indirect gradient path](#indirect-gradient-path)
- [Inductive bias](#inductive-bias)
- [Input gate](#input-gate)
- [Invariance](#invariance)
- [Jacobian matrix](#jacobian)
- [Latency](#latency)
- [Local derivative](#local-derivative)
- [Logistic sigmoid](#sigmoid)
- [Logits](#logits)
- [Long short-term memory (LSTM)](#lstm)
- [Loss](#loss)
- [Matrix transpose](#matrix-transpose)
- [Memory interference](#memory-interference)
- [N-gram](#n-gram)
- [Non-identifiability](#non-identifiability)
- [Optimizer step](#optimizer-step)
- [Output gate](#output-gate)
- [Overfitting](#overfitting)
- [Packed projection](#packed-projection)
- [Parameter](#parameter)
- [Parameter sharing (weight tying)](#parameter-sharing)
- [Peephole connection](#peephole)
- [Preactivation](#preactivation)
- [Product rule](#product-rule)
- [Recurrent neural network (RNN)](#rnn)
- [Recurrent state](#recurrent-state)
- [Regularization](#regularization)
- [Reparameterization](#reparameterization)
- [Reset gate (GRU)](#gru-reset-gate)
- [Sequence length](#sequence-length)
- [Softmax](#softmax)
- [Teacher forcing](#teacher-forcing)
- [Tensor stacking](#tensor-stacking)
- [Throughput](#throughput)
- [Tokenization](#tokenization)
- [Update gate (GRU)](#gru-update-gate)
- [Upstream gradient](#upstream-gradient)
- [Vanilla recurrent neural network](#vanilla-rnn)
- [Vanishing gradient](#vanishing-gradient)
- [Xavier uniform initialization](#xavier-uniform)

<a id="learning"></a>

## Parameters and optimization

[Review the lesson](../conversations/2026-12-28.md#turn-03)

<a id="parameter"></a>

### Parameter

A value the model learns during training. A weight or a bias is a parameter.

**Example** — In h = wx + b, training can adjust w and b. A new observation supplies x.

<a id="parameter-sharing"></a>

### Parameter sharing (weight tying)

Using the same trainable value in multiple places in a computation.

**Example** — An LSTM processes 1,000 tokens with the same forget-gate matrix. Each token can still produce a different gate value.

<a id="loss"></a>

### Loss

A scalar measure of prediction error used as the training objective.

**Example** — For half squared error, a prediction of 7 against a target of 5 gives (7 − 5)² / 2 = 2.

<a id="gradient"></a>

### Gradient

The collection of partial derivatives of a scalar function with respect to its inputs. It gives the local sensitivity to each input.

**Example** — In the two-weight exercise, the loss gradient [4, 6] predicts a change of about 0.06 if only the second weight increases by 0.01.

<a id="gradient-accumulation"></a>

### Gradient accumulation

Adding gradient contributions before a parameter update. Contributions from repeated uses of a shared parameter add by the chain rule. Training loops can also accumulate gradients across batches.

**Example** — Tying the two weights in the exercise gives a derivative of 4 + 6 = 10. Two contributions of 4 and −4 would cancel.

<a id="optimizer-step"></a>

### Optimizer step

One update of the trainable parameters using the computed gradients and the optimizer's rule.

**Example** — A sequence can use w at 1,000 positions before one gradient descent step changes w from 2 to 1.9 with gradient 10 and learning rate 0.01.

<a id="generalization"></a>

## Inductive bias and generalization

[Review the lesson](../conversations/2026-12-28.md#turn-10)

<a id="inductive-bias"></a>

### Inductive bias

An assumption or preference built into a learning method that helps it choose among explanations consistent with the data.

**Example** — A convolution applies the same small detector across an image, favoring patterns that recur at different locations.

<a id="model-generalization"></a>

### Generalization

How well a trained model performs on examples it did not see during training.

**Example** — To test whether an LSTM has learned subject–verb agreement, evaluate it on unseen sentences with intervening nouns. A high forget gate value on one training sentence cannot establish that ability.

<a id="overfitting"></a>

### Overfitting

Fitting details specific to training data in a way that harms performance on new examples.

**Example** — After epoch 8, training loss keeps falling while loss on representative held-out examples consistently rises.

<a id="regularization"></a>

### Regularization

A technique that constrains or discourages particular solutions to improve generalization.

**Example** — Adding a penalty proportional to the sum of squared weights makes large weights more costly during training.

<a id="non-identifiability"></a>

### Non-identifiability

Different parameter settings give the same observable predictions, so those predictions alone cannot uniquely determine the parameters.

**Example** — For y = abx, the pairs (2, 3) and (1, 6) both predict 6x for every x.

<a id="invariance"></a>

### Invariance

A transformation of the input leaves the output unchanged.

**Example** — A classifier is invariant to a particular shift if shifting the dog in the image that way leaves its class scores unchanged.

<a id="equivariance"></a>

### Equivariance

Transforming the input produces a corresponding transformation of the output.

**Example** — With stride one and away from boundary effects, moving an edge two pixels right shifts a convolution's response two pixels right.

<a id="language"></a>

## Language modeling and sequence order

[Review the lesson](../conversations/2026-12-28.md#turn-13)

<a id="tokenization"></a>

### Tokenization

Splitting text into the units a model processes, such as words or subwords.

**Example** — A word tokenizer could split “the dog chased” into “the”, “dog” and “chased”.

<a id="n-gram"></a>

### N-gram

A contiguous sequence of n units. A unigram uses one unit and a bigram uses two.

**Example** — “The dog chased the cat” and “The cat chased the dog” have the same lowercased unigram counts. Only the first contains the bigram “dog chased”.

<a id="embedding"></a>

### Embedding

A vector representation of a discrete item such as a token.

**Example** — Looking up the ID for “dog” in a 300-dimensional embedding table gives the LSTM a vector of 300 numbers.

<a id="recurrent-models"></a>

## Recurrent models and sequence generation

[Review the lesson](../conversations/2026-12-28.md#turn-14)

<a id="rnn"></a>

### Recurrent neural network (RNN)

A network that repeatedly applies a shared update to the current input and the previous state.

**Example** — When processing “the key”, the second update receives the embedding of “key” and a state produced while reading “the”.

<a id="vanilla-rnn"></a>

### Vanilla recurrent neural network

A basic RNN that combines an input projection and a previous-state projection, then applies an activation to get its next hidden state. It has no separate reset or update gates.

**Example** — A scalar vanilla RNN could use hₜ = tanh(2xₜ + 0.5hₜ₋₁). The same weights govern every step.

<a id="lstm"></a>

### Long short-term memory (LSTM)

A recurrent architecture with a cell state for storage and a hidden state for communicating a gated readout.

**Example** — A cell can retain a signal for a singular subject while several intervening words change the visible state.

<a id="gru"></a>

### Gated recurrent unit (GRU)

A recurrent cell with one state, an update gate that mixes old and proposed states, and a reset gate that regulates the previous state's role in the proposal.

**Example** — If the update assigns 0.8 to an old value of 1 and 0.2 to a proposal of 0, the new value is 0.8.

<a id="encoder-decoder"></a>

### Encoder–decoder

A model in which an encoder represents an input sequence and a decoder uses that representation to generate an output sequence.

**Example** — In the copy task, an encoder reads the digits 4, 2, 7. A decoder tries to emit 4, then 2, then 7.

<a id="bos-token"></a>

### Beginning-of-sequence token (BOS)

A special symbol that marks the start of a sequence. Its embedding can supply the decoder's first input before it has generated any tokens.

**Example** — To copy 4, 2, 7, the [decoder](../conversations/2027-01-02.md#turn-09) reads BOS and predicts the first digit, 4.

<a id="additive-attention"></a>

### Additive attention (Bahdanau attention)

A mechanism that adds learned projections of a query and each source state, applies a nonlinearity and scores the result. Normalized scores weight the source states.

**Example** — For three source states, attention weights of 0.1, 0.8 and 0.1 give the second state the largest weight in the current context vector.

<a id="recurrent-attention"></a>

## Attention in a recurrent decoder

[Review the lesson](../conversations/2027-01-02.md#turn-11)

<a id="fixed-length-bottleneck"></a>

### Fixed-length bottleneck

A constraint that forces all source information available to the decoder through a representation whose size stays the same as the source grows.

**Example** — If 4 2 7 and 9 2 7 produce identical final LSTM state pairs, a decoder given only those pairs and BOS must assign the same probabilities to the first digit.

<a id="alignment-score"></a>

### Alignment score

A number that rates how relevant one source position is to the current decoding step, before normalization.

**Example** — When copying the third digit of 4 2 7, the decoder can give the state at position three the highest score.

<a id="softmax"></a>

### Softmax

A function that exponentiates each score and divides by the sum of all the exponentials along a chosen axis. The resulting weights are positive and sum to one.

**Example** — At one decoder step, if the three source scores have exponentials 8, 1 and 1, softmax gives the weights 0.8, 0.1 and 0.1.

<a id="attention-weight"></a>

### Attention weight

The coefficient used to scale one source state in a weighted sum. Softmax makes the weights across source positions sum to one for each decoding step.

**Example** — With weights (0.8, 0.1, 0.1), the decoder multiplies the first source state by 0.8 and the other two by 0.1 each.

<a id="attention-context-vector"></a>

### Context vector

The weighted sum of source states that the decoder reads at one step.

**Example** — If the weights for three states are (0.8, 0.1, 0.1), the context vector is 0.8 h₁ + 0.1 h₂ + 0.1 h₃.

<a id="lstm-gates"></a>

## LSTM memory and gates

[Review the lesson](../labs/lstm-derivation.md#memory-gates)

<a id="recurrent-state"></a>

### Recurrent state

The values a recurrent network carries from one timestep to the next for a particular sequence. In a standard LSTM these are the cell state and the hidden state.

**Example** — While reading “the key to the cabinets”, an LSTM can update its state after every word even when all its learned weights are fixed.

<a id="cell-state"></a>

### Cell state

The internal LSTM memory carried from one timestep to the next. It adds new content to the retained part of the old memory.

**Example** — Starting at zero and retaining everything while adding 0.5 per step gives a cell value of 50 after 100 steps.

<a id="hidden-state"></a>

### Hidden state

In this LSTM, the vector exposed to the next gate computations and to the output head. It is the output gate times the hyperbolic tangent of the cell, coordinate by coordinate.

**Example** — With an open output gate and cell value 0.5, the hidden value is tanh(0.5) ≈ 0.462.

<a id="forget-gate"></a>

### Forget gate

The fraction of each old cell value retained in the next update.

**Example** — A forget value of 0.75 retains 0.6 from a previous cell value of 0.8, before any new write.

<a id="candidate"></a>

### Candidate state

The proposed signed content, usually written gₜ, that the input gate scales before adding it to memory.

**Example** — A proposal of −0.5 can reduce a positive stored value. Its actual contribution depends on the input gate.

<a id="input-gate"></a>

### Input gate

The fraction of the candidate written to each cell coordinate.

**Example** — An input gate of 0.2 and a candidate of −0.5 add −0.1 to the retained memory.

<a id="preactivation"></a>

### Preactivation

The value just before an activation function is applied. For an LSTM gate it is the weighted sum of the current input and previous hidden state plus the bias.

**Example** — With previous hidden value 0.5 and input −1, the output gate's preactivation is 2 × 0.5 + 6 × (−1) − 1 = −6.

<a id="sigmoid"></a>

### Logistic sigmoid

The function σ(a) = 1 / (1 + exp(−a)). In exact arithmetic, every finite real input gives a value strictly between zero and one.

**Example** — An output gate with preactivation −6 passes about 0.25% of the transformed cell value. At zero it passes 50%, and at +6 it passes about 99.75%.

<a id="output-gate"></a>

### Output gate

The factor controlling how much of the transformed cell state appears in the hidden state.

**Example** — An ideal gate of zero gives the same hidden value, zero, for cell values of 0.8 and −0.8.

<a id="peephole"></a>

### Peephole connection

A direct connection from a cell state to a gate calculation.

**Example** — A forget gate with a peephole from the previous cell can use that cell value even when the previous hidden state is zero.

<a id="activation-saturation"></a>

### Activation saturation

A region where an activation function flattens near a limit. Changes in its input barely affect its output, and its local derivative is small.

**Example** — With the output gate open, increasing the cell from 5 to 6 changes tanh from about 0.99991 to 0.99999. The cell grew by 1 while the hidden value barely moved.

<a id="memory-interference"></a>

### Memory interference

Stored information becomes harder to retrieve when other information uses the same memory. In an LSTM, a later write can reinforce or cancel an earlier contribution in the same coordinate.

**Example** — A retained value of 0.495 plus a write of −0.495 produces zero. The opposite pair also produces zero, so the final cell alone cannot reveal the original sign.

<a id="convex-combination"></a>

### Convex combination

A weighted sum with nonnegative weights that add to one. For two scalar inputs the result lies between them.

**Example** — Mixing 0.8 and 0.4 with weights 0.75 and 0.25 gives 0.7. In an LSTM, each coordinate can use its own weights.

<a id="cifg"></a>

### Coupled input and forget gate (CIFG)

An LSTM variant that sets one gate to the complement of the other. In this exercise the input gate is 1 − f, so writing more requires retaining less in the same coordinate.

**Example** — With old memory 0.5 and candidate 0.5 every mixture gives 0.5. Independent gates can keep 0.5 and add 0.5 to reach 1.

<a id="inference-batching"></a>

## Batching and inference performance

[Review the lesson](../conversations/2027-01-02.md#turn-07)

<a id="batch-size"></a>

### Batch size

The number of examples processed together. Each independent LSTM sequence has its own row of hidden and cell states.

**Example** — A batch of 32 sentences gives 32 separate states at each timestep.

<a id="sequence-length"></a>

### Sequence length

The number of positions processed along the time axis of a sequence.

**Example** — With an input shaped [8, 400, 300], each of eight rows has 400 positions with 300 features each.

<a id="latency"></a>

### Latency

The time that elapses from the start of a request or operation until its result is available.

**Example** — If a request waits 5 ms for a batch and takes 25 ms to process, those two stages contribute 30 ms of latency.

<a id="throughput"></a>

### Throughput

The amount of work completed per unit of time, such as requests or token positions per second.

**Example** — Processing 3,200 token positions in 0.4 seconds gives a throughput of 8,000 positions per second.

<a id="tensor-operations"></a>

## Tensor operations in recurrent cells

[Review the lesson](../conversations/2027-01-02.md#turn-01)

<a id="matrix-transpose"></a>

### Matrix transpose

An operation that exchanges rows and columns. Entry (i, j) becomes entry (j, i).

**Example** — An LSTM stores input weights as [4H, D]. With examples arranged in rows, x @ w_ih.T multiplies [B, D] by [D, 4H] and returns [B, 4H].

<a id="broadcasting"></a>

### Broadcasting

Applying an operation across compatible tensor shapes by treating missing or size-one dimensions as repeated.

**Example** — Adding a bias of shape [12] to a projection of shape [2, 12] applies the same bias to both rows.

<a id="concatenation"></a>

### Concatenation

Joining tensors along an existing dimension while retaining each input value.

**Example** — Joining two [2, 4] projections along the last dimension produces [2, 8]. Adding them instead produces [2, 4].

<a id="tensor-stacking"></a>

### Tensor stacking

Joining tensors of the same shape along a new axis. Each index on that axis selects one of the original tensors.

**Example** — Given 100 hidden states of shape [32, 512], torch.stack(outputs, dim=1) creates a time axis and returns [32, 100, 512]. Position zero holds the first updated state.

<a id="elementwise-operation"></a>

### Element-wise operation

Applying an operation separately at corresponding positions in tensors.

**Example** — In r * hn, each reset value multiplies the recurrent candidate projection at the same batch row and hidden coordinate.

<a id="gru-gates"></a>

## GRU reset and update gates

[Review the lesson](../conversations/2026-12-30.md#turn-05)

<a id="packed-projection"></a>

### Packed projection

A single matrix multiplication that computes several linear transformations by stacking their weight matrices along the output dimension.

**Example** — A GRU multiplies an input of shape [B, D] by a transposed weight of shape [D, 3H]. Split the result along its last dimension to get three [B, H] blocks for reset, update and candidate.

<a id="gru-reset-gate"></a>

### Reset gate (GRU)

In the notebook's GRU, this gate scales the transformed previous state inside the candidate calculation.

**Example** — If the recurrent projection for one coordinate is −0.8 and its reset gate is 0.25, it contributes −0.2 to the candidate before tanh.

<a id="gru-update-gate"></a>

### Update gate (GRU)

The gate that mixes the old state and candidate coordinate by coordinate. In the PyTorch convention, z weights the old state and 1 − z weights the candidate.

**Example** — With z = 0.75, an old value of 0.6 and a candidate of −0.2 give a new value of 0.75 × 0.6 + 0.25 × (−0.2) = 0.4.

<a id="rnn-equivalence"></a>

## Recurrent models, representation and training

[Review the lesson](../research/zero-reset.md)

<a id="expressive-power"></a>

### Expressive power

The functions an architecture can represent for some choice of its parameters.

**Example** — A modified cell can encode a tanh RNN exactly even if a particular training run never finds that solution.

<a id="reparameterization"></a>

### Reparameterization

A change in how parameters describe a function. Corresponding settings can give identical predictions and different gradients in their own coordinates.

**Example** — Representing a weight W by A = −2W changes the derivative of the same loss with respect to A by a factor of −1/2.

<a id="jacobian"></a>

### Jacobian matrix

A matrix of partial derivatives. Entry (i, j) measures how output i changes locally when input j changes.

**Example** — For a 24-dimensional recurrent state, the derivative of the final state with respect to the initial state is a 24 × 24 Jacobian.

<a id="logits"></a>

### Logits

The scores a classifier or language model produces before converting them into probabilities.

**Example** — In the five-symbol experiment, each output step produces five logits, one per possible next symbol.

<a id="teacher-forcing"></a>

### Teacher forcing

Training a sequence generator by supplying the true previous output as the next input.

**Example** — If the target starts with 3, 1 and the model predicts 4 first, the next training input is still 3.

<a id="greedy-decoding"></a>

### Greedy decoding

Choosing the highest-scoring output at each generation step and feeding that choice into the next step.

**Example** — If 4 has the largest first-step score, the copy model emits 4 and uses it as its next input.

<a id="xavier-uniform"></a>

### Xavier uniform initialization

A method of drawing initial weights from a symmetric uniform distribution whose width depends on both input and output dimensions.

**Example** — For a 24 × 24 matrix with unit gain, the endpoints are ±√(6 / 48), approximately ±0.354.

<a id="differentiating-gru"></a>

## Differentiating a GRU

[Review the lesson](../conversations/2026-12-31.md#turn-01)

<a id="automatic-differentiation"></a>

### Automatic differentiation

Computing derivatives by applying the chain rule to the operations a program executes.

**Example** — PyTorch autograd traces the operations in a GRU cell to compute the derivative of its new state with respect to the old state.

<a id="chain-rule"></a>

### Chain rule

Multiply local derivatives along each path from an input to an output, then add the contributions of the paths.

**Example** — In a scalar GRU, the update gate changes with the old state at rate z′. The output changes with the gate at rate h − n, so this path contributes (h − n)z′.

<a id="product-rule"></a>

### Product rule

Differentiate one factor at a time, multiplying by the other unchanged factor, and add the two terms.

**Example** — For the candidate's reset product r × u, the derivative is r′ × u + r × u′. A changing reset gate has no first-order effect through that product when u is zero.

<a id="indirect-gradient-path"></a>

### Indirect gradient path

A route through an intermediate quantity that also depends on the input being differentiated.

**Example** — A change in the previous GRU state can change the reset gate, which changes the candidate and then the output.

<a id="recurrent-gradients"></a>

## Gradients through time

[Review the lesson](../labs/lstm-derivation.md#cell-gradient)

<a id="bptt"></a>

### Backpropagation through time (BPTT)

Applying the chain rule backward through an unrolled recurrent network and summing contributions to each shared parameter.

**Example** — In a two-step RNN, a loss on step two can contribute to the shared weight through its use at step two and through the state produced at step one.

<a id="upstream-gradient"></a>

### Upstream gradient

The loss derivative arriving at the output of an operation during backpropagation. It includes contributions from all later uses of that output.

**Example** — If the loss derivative arriving at the cell is 2 and the forget gate is 0.5, the direct path sends 2 × 0.5 = 1 back to the previous cell.

<a id="local-derivative"></a>

### Local derivative

The derivative of one operation's output with respect to one input, holding the other inputs to that operation fixed.

**Example** — For the product f × c, the local derivative with respect to f is c. If c is 0.5, an upstream gradient of 2 sends a gradient of 1 to f.

<a id="direct-memory-path"></a>

### Direct memory path

The route that carries old state through the retention terms while holding gates and candidates fixed. Its one-step derivative is the forget gate in an LSTM and the update gate in the notebook's GRU.

**Example** — Two successive forget values of 0.8 and 0.5 transmit a factor of 0.4 along this path. Feedback through the hidden state can add other contributions.

<a id="vanishing-gradient"></a>

### Vanishing gradient

A gradient that shrinks over many operations, leaving earlier computations with a weak learning signal.

**Example** — Multiplying by 0.9 at each of 100 steps leaves about 0.0000266 of the original gradient along that path.

<a id="exploding-gradient"></a>

### Exploding gradient

A gradient that grows excessively across many operations and can destabilize parameter updates.

**Example** — A local derivative of 1.1 repeated 100 times multiplies a gradient by about 13,781.

## Maintaining the appendix

Edit [terms.json](terms.json) and keep existing IDs stable. Lesson paths are relative to the project root. Run `python vocabulary/build.py` from the root to refresh this page. Run `python vocabulary/build.py --check` to check it.
