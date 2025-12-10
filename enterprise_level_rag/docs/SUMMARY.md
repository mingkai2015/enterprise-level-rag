# 🔥 RAG from Scratch - Complete Knowledge Map

> Based on the official LangChain RAG from Scratch series

---

## 📊 Knowledge System Mind Map

```
Complete RAG System
│
├─ 📌 Core Concepts
│  ├─ Indexing
│  ├─ Retrieval
│  └─ Generation
│
├─ 🔄 Query Optimization (Query Translation)
│  ├─ Horizontal Expansion
│  │  ├─ Multi-Query (Multiple query generation)
│  │  └─ RAG-Fusion (Fusion + RRF reranking)
│  ├─ Vertical Decomposition
│  │  └─ Decomposition (Question decomposition)
│  └─ Abstraction
│     ├─ Step-Back (Step-back prompting)
│     └─ HyDE (Hypothetical Document Embeddings)
│
├─ 🚦 Intelligent Routing
│  ├─ Logical Routing
│  │  └─ Based on LLM + Structured Output
│  └─ Semantic Routing
│     └─ Based on vector similarity matching
│
├─ 🔍 Advanced Query Construction
│  ├─ Text-to-SQL
│  ├─ Text-to-Cypher (Graph databases)
│  └─ Self-Query Retriever (Advanced vector store queries)
│
├─ 📚 Indexing Optimization
│  ├─ Chunk Optimization
│  │  ├─ Character Splitter
│  │  ├─ Semantic Splitter
│  │  ├─ Markdown Splitter
│  │  └─ Code Splitter
│  ├─ Multi-Representation Indexing
│  │  ├─ Parent Document Retriever
│  │  ├─ Multi-Vector Retriever
│  │  └─ Unstructured (Image/table extraction)
│  ├─ Specialized Embeddings
│  │  └─ ColBERT (Token-level retrieval)
│  └─ Hierarchical Indexing
│     └─ RAPTOR (Recursive abstractive processing)
│
├─ 🎯 Retrieval Enhancement
│  ├─ Re-ranking
│  │  ├─ RRF (Reciprocal Rank Fusion)
│  │  ├─ Cohere Rerank
│  │  └─ MTEB Leaderboard open-source models
│  └─ Active Retrieval
│     ├─ CRAG (Corrective RAG)
│     └─ Self-RAG (Self-reflective RAG)
│
├─ 💡 Generation Optimization
│  └─ Self-Critique (Self-critique loop)
│
└─ 📊 Evaluation System
   └─ RAGAS Evaluation Framework
      ├─ Generation Metrics
      │  ├─ Faithfulness
      │  └─ Answer Relevance
      └─ Retrieval Metrics
         ├─ Context Precision
         └─ Context Recall
```

---

## 📖 Detailed Knowledge Analysis

### 1️⃣ RAG Core Concepts

#### 🎯 Why Do We Need RAG?

**Data Challenges**：
- ✅ **Limited Context Window**: Even with 1M tokens, still limited compared to full data corpus
- ✅ **Insufficient Training Data**: 10T+ training data is just the tip of the iceberg compared to global data (95% private)
- ✅ **Knowledge Update Lag**: Cannot access new knowledge after model training

**RAG Value**：
- 💡 Supplement external knowledge
- 💡 Handle private data
- 💡 Improve answer accuracy
- 💡 Reduce hallucinations

#### 🔧 Three Core Stages

```mermaid
graph LR
    A[Documents] -->|Indexing| B[Vector Store]
    C[User Query] -->|Retrieval| B
    B -->|Relevant Docs| D[LLM]
    C -->|Original Query| D
    D -->|Generation| E[Answer]
```

**Indexing**：
- Document loading → Text splitting → Vectorization → Storage
- Key: Embedding Model + Vector Store
- Technology: HNSW index algorithm, cosine similarity

**Retrieval**：
- Query vectorization → Similarity search → Top-K documents
- Returns: Document content + metadata

**Generation**：
- Input: Query + retrieved context
- Process: LLM generates answer
- Output: Final response

---

### 2️⃣ Query Optimization (Query Translation)

> 💡 Core Idea: Transform from "single bullet" to "shotgun" for better hit rate

#### 🔸 Horizontal Expansion: One Question → Multiple Questions

**Multi-Query**
```
Original Question: "What is task decomposition?"
↓
Generate 5 related questions:
1. What is the definition of task decomposition?
2. How to perform task decomposition?
3. What are the methods for task decomposition?
4. What is the role of task decomposition in LLM Agents?
5. What are the best practices for task decomposition?
```

**Implementation**：
```python
Prompt Template:
"Generate 5 related questions from different perspectives for vector store retrieval"

Retrieval Flow:
1. Generate multiple questions
2. Retrieve separately
3. Merge and deduplicate (Union)
4. Feed to LLM for generation
```

**RAG-Fusion (Upgraded Version)**
```
Multi-Query + RRF Reranking

Core Improvements:
- Not just simple document merging
- Leverages document rankings across multiple retrievals
- High frequency + high ranking = higher weight
- Final reordering by weight
```

**RRF Formula**：
```
Score(doc) = Σ 1/(k + rank_i)
Where:
- rank_i: Document ranking in the i-th retrieval
- k: Constant (typically 60)
```

#### 🔸 Vertical Decomposition: Question → Sub-questions

**Decomposition**
```
Complex Question: "How do LLM Agents use task decomposition for planning?"
↓
Sub-questions:
1. What is task decomposition?
2. What is the planning mechanism of LLM Agents?
3. How is task decomposition applied in Agents?

Processing Methods:
- Progressive answering (each answer builds on previous ones)
- Or parallel answering then merge
```

**Implementation Key Points**：
- ✅ Sub-questions should be independently answerable
- ✅ Retain original question and context
- ✅ Can process progressively (previous answer as background for next)

#### 🔸 Abstraction: Specific → Abstract

**Step-Back**
```
Specific Question: "What are the new features in Python 3.11?"
↓
Abstract Question: "What are the characteristics of Python version evolution?"

Retrieval Strategy:
- Retrieve both specific and abstract questions
- Abstract question provides broader background
- Specific question provides precise information
```

**HyDE (Hypothetical Document Embeddings)**
```
Question: "What is vector retrieval?"
↓
Generate Hypothetical Document:
"Vector retrieval is a technique for finding similar vectors in high-dimensional space...
It computes cosine similarity between vectors...applied in recommendation systems..."

Retrieval Strategy:
- Use hypothetical document instead of question for retrieval
- Document vs document matching may be more accurate
- Expands the semantic search space
```

---

### 3️⃣ Intelligent Routing

> 💡 Core Idea: Different questions, different strategies, different data sources

#### 🚦 Application Scenarios

**Multi-Data Source Selection**：
```
Question Type                    →  Best Data Source
────────────────────────────────────────────────────
"When did Lu Xun go to Shanghai?"  →  Graph DB (clear relationships)
"Python code examples"             →  Vector store (semantic matching)
"Sales data statistics"            →  Relational DB (structured)
"Product review analysis"          →  Vector store (unstructured)
```

**Multi-Prompt Selection**：
```
Question                       →  Prompt Template
────────────────────────────────────────────────────
"Explain black holes"          →  Physics expert template
"Solve linear equations"       →  Mathematics expert template
"Translate to English"         →  Translation expert template
```

#### 🔸 Logical Routing

**Based on LLM Decision**：
```python
# 1. Define routing targets
class RouteChoice(BaseModel):
    datasource: Literal["python_docs", "js_docs", "go_docs"]

# 2. Use LLM for decision making
llm_with_structure = llm.with_structured_output(RouteChoice)

system_prompt = """
You are a router that routes questions to corresponding documentation based on programming language:
- Python questions → python_docs
- JavaScript questions → js_docs
- Go questions → go_docs
"""

# 3. Get routing decision
result = llm_with_structure.invoke([system, question])
# result.datasource → "python_docs"
```

**Advantages**：
- ✅ Flexible, can handle complex rules
- ✅ Supports multi-classification
- ✅ High interpretability

**Disadvantages**：
- ❌ Requires LLM call (cost + latency)
- ❌ Depends on LLM understanding

#### 🔸 Semantic Routing

**Based on Vector Similarity**：
```python
# 1. Prepare prompt templates
physics_template = "You are a physicist, explaining physical phenomena..."
math_template = "You are a mathematician, solving mathematical problems..."

# 2. Vectorize everything
question_embedding = embeddings.embed_query(question)
template_embeddings = [
    embeddings.embed_query(physics_template),
    embeddings.embed_query(math_template)
]

# 3. Calculate cosine similarity
similarities = [
    cosine_similarity(question_embedding, templ_emb) 
    for templ_emb in template_embeddings
]

# 4. Select the most similar template
best_template = templates[similarities.index(max(similarities))]
```

**Advantages**：
- ✅ Fast (no LLM call needed)
- ✅ Low cost
- ✅ Suitable for fixed options

**Disadvantages**：
- ❌ Only handles semantic matching
- ❌ Not suitable for complex logic

---

### 4️⃣ Advanced Query Construction

> 💡 Core Idea: Transform natural language into database-specific query languages

#### 🔄 Why Is It Needed?

**Problem**: Different stores have different query languages
```
Storage Type          →  Query Language
──────────────────────────────────────────
Vector Store          →  Natural language / Advanced filtering
Relational Database   →  SQL
Graph Database        →  Cypher
NoSQL                 →  Their own DSL
```

**Limitations of Natural Language**：
- Structured data doesn't understand text
- Metadata filtering requires specific formats
- Complex queries need specialized syntax

#### 🔸 Text-to-SQL

```
Natural Language: "Query products with sales over 1 million in 2024"
↓
SQL:
SELECT product_name, SUM(sales) as total_sales
FROM sales
WHERE year = 2024
GROUP BY product_name
HAVING SUM(sales) > 1000000
```

**Implementation Key Points**：
- Provide database schema
- Few-shot examples
- LLM generates SQL
- Validate and execute

#### 🔸 Text-to-Cypher (Graph Database)

```
Natural Language: "In which year did Lu Xun move to Shanghai?"
↓
Cypher:
MATCH (p:Person {name: "Lu Xun"})-[r:MOVED_TO]->(c:City {name: "Shanghai"})
RETURN r.year
```

**Graph Database Advantages**：
- Clear entity relationships
- Multi-hop queries
- Path finding

#### 🔸 Self-Query Retriever

**Metadata Queries for Vector Stores**：
```python
# Question: "Videos about LangChain released after 2024"

# 1. Define metadata structure
class QueryMetadata(BaseModel):
    content_search: str  # "LangChain"
    earliest_date: date  # 2024-01-01

# 2. LLM extracts structured query
structured_query = llm.with_structured_output(QueryMetadata)
result = structured_query.invoke(question)

# 3. Convert to vector store query format
# (Different vector stores have different syntax, need Translator)
translator = ChromaTranslator()
query = translator.translate(result)

# 4. Execute query
docs = vector_store.query(query)
```

**Key Points**：
- ✅ Need to know metadata structure
- ✅ Need corresponding Translator
- ✅ Combines semantic search + filtering

---

### 5️⃣ Indexing Optimization

> 💡 Core Idea: Good indexing is the foundation of successful retrieval

#### 🔸 Chunk Optimization

**Why Chunk?**
- ❌ Entire document retrieval: Cannot precisely locate
- ❌ Chunks too large: Redundant retrieved content
- ❌ Chunks too small: Incomplete context
- ✅ Appropriate chunks: Precise + Complete

**Chunking Strategies**：

| Method | Use Case | Advantages |
|--------|----------|------------|
| Character Splitter | General text | Simple and fast |
| Recursive Character | General text | Maintains paragraph integrity |
| Markdown Splitter | Markdown documents | Maintains structure |
| Code Splitter | Code files | Keeps code blocks intact |
| Semantic Splitter | Long text | Strong semantic coherence |

**Chunk Overlap**：
```
Document: [A B C D E F G H I J]

Chunk Size = 4, Overlap = 1:
Chunk 1: [A B C D]
Chunk 2:       [D E F G]
Chunk 3:             [G H I J]

Purpose: Maintain context continuity
```

#### 🔸 Multi-Representation Indexing

**Core Idea**: Use fine-grained for matching, coarse-grained for generation

```
Original Document (Large)
    ↓
Generate Summary (Small)  ← For retrieval matching
    ↓
Store in vector store: Summary + Original doc ID
    ↓
During retrieval: Match Summary → Return original document
```

**Implementation Patterns**：

**1. Parent Document Retriever**
```
Large Document
  ├─ Small chunk 1 (for retrieval)
  ├─ Small chunk 2 (for retrieval)
  └─ Small chunk 3 (for retrieval)

Retrieval: Match small chunks → Return entire large document
```

**2. Multi-Vector Retriever**
```
Document
  ├─ Summary (for retrieval)
  ├─ Hypothetical question 1 (for retrieval)
  ├─ Hypothetical question 2 (for retrieval)
  └─ Original document (for return)

Retrieval: Match multiple representations → Return original document
```

**3. Image/Table Processing**
```
PDF Document
  ├─ Text content → Direct vectorization
  ├─ Images → Multimodal model → Text description → Vectorization
  └─ Tables → Multimodal model → Text description → Vectorization

Tool: Unstructured library
```

**Two Stores**：
- ✅ **Vector Store**: Stores Summary/questions (fine-grained)
- ✅ **Document Store**: Stores original documents (coarse-grained)
- ✅ **Association**: Linked via doc_id

#### 🔸 Hierarchical Indexing

**RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)**

**Construction Process**：
```
Level 0: [Doc1] [Doc2] [Doc3] [Doc4] [Doc5] [Doc6]
           ↓ Clustering + Summarization
Level 1: [Summary1(Doc1,Doc2)] [Summary2(Doc3,Doc4)] [Summary3(Doc5,Doc6)]
           ↓ Clustering + Summarization
Level 2: [Summary(All)]
```

**Retrieval Strategies**：

1. **All-Level Retrieval**: Search across all levels
2. **Tree Traversal**: Start from top, drill down level by level

**Advantages**：
- ✅ Multi-granularity abstraction
- ✅ Suitable for scenarios with diverse documents
- ✅ Can navigate up and down (specific ↔ general)

**Implementation Key Points**：
- Use clustering algorithms (e.g., K-Means + UMAP)
- Use LLM to generate summaries at each level
- Preserve hierarchical relationships

---

### 6️⃣ Retrieval Enhancement

> 💡 Core Idea: Two-stage retrieval + active correction

#### 🔸 Re-ranking

**Why Is It Needed?**
```
First Stage Retrieval: 
- Goal: Recall relevant documents (broad)
- Method: Vector similarity
- Result: Top 20-50 documents

Second Stage Ranking:
- Goal: Precise ordering (focused)
- Method: Specialized Rerank model
- Result: Top 3-5 most relevant documents
```

**RRF (Reciprocal Rank Fusion)**

Multi-query fusion ranking：
```python
def reciprocal_rank_fusion(results, k=60):
    scores = {}
    for docs in results:  # Results from each query
        for rank, doc in enumerate(docs):
            if doc not in scores:
                scores[doc] = 0
            scores[doc] += 1 / (rank + k)
    
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

**Rerank Models**

| Type | Representative | Features |
|------|----------------|----------|
| Closed-source | Cohere Rerank | Supports 100+ languages, excellent performance |
| Open-source | MTEB Leaderboard models | Local deployment, free |

**Usage Scenario**：
```python
# LangChain integration
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CohereRerank

base_retriever = vector_store.as_retriever(search_kwargs={"k": 20})
compressor = CohereRerank(top_n=3)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)
```

#### 🔸 Active Retrieval

**CRAG (Corrective RAG)**

**Core Flow**：
```
1. Initial retrieval → Get documents
2. Relevance assessment → LLM judges each document
3. Decision:
   - CORRECT (high relevance): Use directly
   - AMBIGUOUS (medium relevance): Filter + refine
   - INCORRECT (low relevance): Supplement with web search
4. Generate answer
```

**Three-Level Decision**：
- ✅ **CORRECT**: 70%+ documents relevant
- ⚠️ **AMBIGUOUS**: 30%-70% documents relevant → Filter
- ❌ **INCORRECT**: <30% documents relevant → Web search

**Self-RAG (Self-Reflective RAG)**

**Core Flow**：
```
1. Decide whether to retrieve?
   - Simple question: Answer directly (save cost)
   - Complex question: Need retrieval

2. Retrieve + relevance judgment
   - Filter irrelevant documents

3. Generate answer

4. Self-reflection:
   - Is answer based on documents? (Hallucination detection)
   - Does answer address the question? (Quality check)

5. If unsatisfied → Retry or adjust
```

**Comparison**：

| Feature | CRAG | Self-RAG |
|---------|------|----------|
| Focus | Document quality | Generation quality |
| Detection timing | After retrieval | Before retrieval + after generation |
| Correction method | Web search | Regenerate |
| Use case | Documents may be irrelevant | Need high-quality answers |

---

### 7️⃣ Evaluation System

> 💡 Core Idea: RAG system quality needs quantitative evaluation

#### 📊 RAGAS Evaluation Framework

**Four Dimensions**：

```
RAG Evaluation
│
├─ Generation (Generation Quality)
│  ├─ Faithfulness
│  │  └─ Is the answer based on retrieved documents?
│  │     No hallucinations? No fabrications?
│  │
│  └─ Answer Relevance
│     └─ Does the answer address the user's question?
│        No off-topic? No irrelevant responses?
│
└─ Retrieval (Retrieval Quality)
   ├─ Context Precision
   │  └─ Are retrieved documents accurate?
   │     Any noise? Any irrelevant content?
   │
   └─ Context Recall
      └─ Are retrieved documents fully utilized?
         Any omissions? Any waste?
```

**Evaluation Process**：
```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

# Prepare evaluation data
eval_data = {
    "question": ["Question 1", "Question 2"],
    "answer": ["Answer 1", "Answer 2"],
    "contexts": [["Doc 1", "Doc 2"], ["Doc 3"]],
    "ground_truth": ["Ground truth 1", "Ground truth 2"]
}

# Execute evaluation
result = evaluate(
    eval_data,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)

# View scores
print(result)
```

**RAGAS Features**：
- ✅ Automatically generates test data
- ✅ Standardized evaluation metrics
- ✅ Integrates with LangSmith
- ✅ Supports custom metrics

---

## 🎯 Practical Recommendations

### Progressive Optimization Path

**Level 1: Basic RAG**
```
✓ Document loading + splitting
✓ OpenAI/Ollama Embeddings
✓ Chroma vector store
✓ Simple retrieval + LLM generation
```

**Level 2: Query Optimization**
```
✓ Multi-Query (simple implementation, obvious effects)
✓ RAG-Fusion (add RRF reranking)
```

**Level 3: Routing + Advanced Queries**
```
✓ Semantic Routing (prompt selection)
✓ Self-Query Retriever (metadata filtering)
```

**Level 4: Indexing Optimization**
```
✓ Parent Document Retriever
✓ Image/table extraction (Unstructured)
```

**Level 5: Retrieval Enhancement**
```
✓ Cohere Rerank or open-source models
✓ CRAG (document quality detection)
```

**Level 6: Generation Optimization + Evaluation**
```
✓ Self-RAG (self-reflection)
✓ RAGAS evaluation
```

### Technology Selection Recommendations

#### Vector Store

| Store | Use Case | Features |
|-------|----------|----------|
| Chroma | Development/Prototype | Embedded, no service required |
| Pinecone | Production | Managed service, high performance |
| Weaviate | Enterprise | Open-source, feature-rich |
| Milvus | Large-scale | Distributed, scalable |

#### LLM Selection

| Provider | Model | Advantages | Disadvantages |
|----------|-------|------------|---------------|
| OpenAI | GPT-4/3.5 | Good performance, stable | High cost, network restrictions |
| Ollama | Qwen/Llama | Free, local deployment | Requires GPU, slower |
| Claude | Claude 3 | Long context (200K) | Expensive |

#### Embedding Selection

| Model | Dimensions | Features |
|-------|------------|----------|
| text-embedding-3-small | 1536 | OpenAI, general purpose |
| text-embedding-3-large | 3072 | OpenAI, more precise |
| nomic-embed-text | 768 | Ollama, local |
| BGE-large | 1024 | Open-source, good for Chinese |

---

## 🔗 Key Resources

### Official Resources
- **RAG from Scratch Video Series**: YouTube - LangChain
- **LangChain Documentation**: https://python.langchain.com/
- **LangSmith Platform**: https://smith.langchain.com/
- **LangGraph Tutorial**: https://langchain-ai.github.io/langgraph/

### Open-Source Tools
- **Chroma**: Vector database
- **Unstructured**: Document parsing (images/tables)
- **RAGAS**: RAG evaluation framework
- **Ollama**: Local LLM management

### Learning Resources
- **MTEB Leaderboard**: Embedding model rankings
- **Hugging Face**: Open-source models
- **LangChain Cookbook**: Practical examples

---

## 📚 Summary

### Key Success Factors for RAG

1. **Data Quality** > Algorithm Optimization
   - Garbage in, garbage out
   - Good chunking > complex retrieval

2. **Evaluation-Driven** > Blind Optimization
   - Use RAGAS to quantify effects
   - A/B test different strategies

3. **Progressive Improvement** > All-at-Once
   - Start with basic RAG
   - Gradually add advanced features

4. **Cost Awareness**
   - Rerank with LLM every time? Too expensive
   - Semantic Routing can save money
   - Ollama local deployment is free

5. **Scenario Adaptation**
   - Enterprise knowledge base → Multi-Representation
   - Code Q&A → Code Splitter
   - Mixed text/images → Unstructured

### Future Directions

- 🔮 **Long Context**: Windows getting larger, but RAG still valuable
- 🔮 **Multimodal**: RAG for images, audio, video
- 🔮 **GraphRAG**: Integration with knowledge graphs
- 🔮 **Agent + RAG**: Dynamic decision-making retrieval
- 🔮 **Real-time RAG**: Real-time data updates

---

**Last Updated**: 2025-12-10  
**Source**: LangChain RAG from Scratch Series  
**Organized**: Based on 5 video transcripts

