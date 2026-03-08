# Skip-Gram with Negative Sampling 

Implementation of the Skip-Gram model with negative sampling for learning word embeddings using NumPy. This project demonstrates how word embeddings capture semantic relationships between words through neural network training.


## 📖 Training

### Single Training Step

```python
def train_step(
        self,
        input_word_idx: np.ndarray,
        target_word_idx: np.ndarray,
        negative_samples: np.ndarray,
        learning_rate: float,
    ):
        """
        Perform a single training step.

        Args:
            input_word_idx: int - index of input word
            target_word_idx: int - index of target word
            negative_samples: shape (K,) - indices of negative samples
            learning_rate: float - learning rate for weight updates
        """
        v_i = self.W_in[input_word_idx]  # shape (embedding_dim,)
        v_p = self.W_out[target_word_idx]  # shape (embedding_dim,)
        v_n = self.W_out[negative_samples]  # shape (K, embedding_dim)

        # Positive sample loss
        pos_score = sigmoid(np.dot(v_i, v_p))  # shape (1,)
        pos_loss = -np.log(pos_score + 1e-9)
        grad_pos = pos_score - 1

        # Negative sample loss
        neg_scores = sigmoid(-v_i @ v_n.T)  # shape (K,)
        neg_loss = -np.sum(np.log(neg_scores + 1e-9))
        grad_neg = 1 - neg_scores

        # Total loss
        total_loss = pos_loss + neg_loss

        # Update
        self.W_out[target_word_idx] -= learning_rate * grad_pos * v_i
        self.W_out[negative_samples] -= learning_rate * (grad_neg[:, None] * v_i[None, :])
        self.W_in[input_word_idx] -= learning_rate * (
            grad_pos * v_p + np.sum(grad_neg[:, None] * v_n, axis=0)
        )

        return total_loss
```

### Full Training Loop

```python
def train_skip_gram(
    model: SkipGramModel,
    data_loader: DataLoader,
    epochs: int,
    learning_rate: float,
):
    """
    Train the Skip-Gram model.

    Args:
        model: SkipGramModel instance
        data_loader: DataLoader instance
        epochs: int - number of training epochs
        learning_rate: float - learning rate for weight updates
    """
    for epoch in range(epochs):
        total_loss = 0
        for batch in data_loader:
            input_word_idx, target_word_idx, negative_samples = batch
            loss = model.train_step(
                input_word_idx,
                target_word_idx,
                negative_samples,
                learning_rate,
            )
            total_loss += loss

        avg_loss = total_loss / len(data_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
```

### Retrieving Embeddings

After training is complete, you can extract word embeddings from the model:

```python
# Get all embeddings as a dictionary
embeddings = skip_gram.get_embeddings()

# Access embedding for a specific word
word_embedding = embeddings["king"]
```

## 🏗️ Project Structure

```
skip-gram/
├── skip_gram_model.ipynb    # Main implementation notebook
├── pyproject.toml          # Project dependencies
├── README.md               # This file
└── data/
    └── shakespeare.txt     # Training corpus
```

## 🔍 How It Works

### Skip-Gram with Negative Sampling

The Skip-Gram model predicts context words given a target word, trained as a binary classification problem to handle the computational complexity of softmax over large vocabularies. For the sentence "the quick brown fox", with window size 2:

- Target: "quick" → Context: ["the", "brown"]
- Target: "brown" → Context: ["quick", "fox"]

Instead of predicting all vocabulary words, negative sampling trains binary classifiers for target-context pairs vs. randomly sampled negative pairs.


## 📚 References

- [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) - Mikolov et al.
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) - Mikolov et al.
