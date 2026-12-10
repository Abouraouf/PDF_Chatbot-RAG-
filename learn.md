# RAG Study Topics

## basics before starting the rag

### 1. What is an LLM?

- **What:** A Large Language Model (LLM) is an AI model trained on massive amounts of text to understand and generate human language.
- **How:** It learns patterns and relationships between words during training. When given a question or instruction, it processes the input and predicts the next token repeatedly until it generates a complete response.
- **Why:** LLMs allow applications to understand and generate human-like language, answer questions, summarize documents, translate text, and perform many other language-related tasks.

### 2. Tokens and Tokenization

- **What:** Tokens are the basic units of text that an LLM processes. A token can be a complete word, part of a word, punctuation, or even a character. Tokenization is the process of breaking text into these smaller units.
- **How:** A tokenizer converts text into tokens and assigns each token a numerical identifier (token ID), which the model can process.
- **Why:** LLMs process text as tokens rather than directly as words or sentences. Tokens determine how much information a model can process within its context window and how much text it can generate.

### 3. Embeddings

- **What:** Embeddings are numerical representations of data (such as text) in the form of vectors (lists of numbers) that capture its semantic meaning.
- **How:** An embedding model processes text and converts it into a numerical vector based on the patterns and relationships it has learned during training. Texts with similar meanings generally produce vectors that are close to each other in vector space.
- **Why:** Embeddings allow computers to compare texts based on their meaning rather than just matching exact words. In RAG, they are used to represent documents and user queries as vectors, allowing the system to retrieve relevant information through similarity search, even when different words are used.

### Context Window

- **What:** The context window is the maximum number of tokens an LLM can process in a single forward pass, including input and generated output, subject to the model's input and output limits.

- **How:** The input text is converted into tokens. The model processes these tokens together with the available instructions and conversation context using its Transformer architecture and attention mechanism. It then generates a response token by token. The input and output must respect the context-window capacity.

- **Why:** It determines how much information an LLM can consider at once. In RAG, it limits how much retrieved document content can be supplied to the model when generating an answer.

### Transformers

- **What:** a transfomer is a deep learning neural network architecture designed to process sequential data, such as text, by using attention mechanisms to identify relationships between elements in a sequence. in simple terms ot os the architecture behind modern LLMs that allow them to process language and understand contextual relationships between tokens

- **How:** a transformer processes text through several stages:
tokenization -> embedding -> positional information(information about token positions is added so the model understands word order) -> attention mechanism (the model identifies relationsship between tokens and determines which tokens are relevant to one another) -> feed-forward network: the model further processes the information learned through attention->output(the processes information is used for a task, such as predicting the next token in an LLM).
-  **Why:** Transformers allow LLMs to process language and understand contextual relationships between tokens, making them effective for tasks such as text generation, translation, and question answering.

### Attention Mechanism

- **What:** Attention is a mechanism that calculates how relevant tokens are to one another, allowing the model to build contextual representations.

- **How:** The model generates Query (Q), Key (K), and Value (V) vectors from token representations. It compares Queries with Keys to calculate relevance scores. Softmax converts these scores into attention weights, which are applied to the corresponding Value vectors. The weighted values are then combined to produce contextual representations.

- **Why:** Attention allows LLMs to understand relationships between tokens and interpret words based on their surrounding context.


### Inference and Text Generation

### Hallucinations

### Prompt Engineering

### Temperature

### LLM API

## RAG
1. what happens when you enter a prompt ?, what is the purpuce of contexts
2. What RAG Is and Why It’s Useful
3. what is langchain ??
3. PDF Text Extraction and Its Limitations
4. Chunking: Chunk Size, Overlap, and Why They Matter
5. Embeddings: What They Represent and Why Similar Meanings Can Have Similar Vectors
6. Vector Databases and PostgreSQL with pgvector
7. Similarity Search, Especially Cosine Distance
8. How Retrieved Context Is Passed to a Chat Model
9. Prompting the Model to Answer from Context and Say When It Doesn’t Know
10. How to Evaluate Whether a RAG System Is Working


