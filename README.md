# The Role of Small Models
[![Awesome](https://awesome.re/badge.svg)]() 
[![PDF](https://img.shields.io/badge/PDF-2409.06857-green)](https://arxiv.org/abs/2409.06857)
[![PDF](https://img.shields.io/badge/PDF-Computational%20Linguistics%202026-10868)](https://doi.org/10.1162/COLI.a.652)
![GitHub License](https://img.shields.io/github/license/tigerchen52/role_of_small_models)
![](https://img.shields.io/badge/PRs-Welcome-red) 

This work is accepted in Computational Linguistics, and we welcome any comments or suggestions. 

Please feel free to reach out if you find we have overlooked any relevant papers.

<!-- Big font size -->
<h2 align="center">
What Is the Role of Small Models in the LLM Era?: A Survey
</h2> 

<p align="center">
    Lihu Chen<sup>1</sup>&nbsp&nbsp
    Gaël Varoquaux<sup>2</sup>&nbsp&nbsp
</p>  


<p align="center">
<sup>1</sup> Cedar, Inria Saclay & Imperial College London, UK &nbsp&nbsp
<sup>2</sup>  Soda, Inria Saclay, France &nbsp&nbsp
</p>
<div align="center">
  <img src="imgs/collaboration.png" width="500"><br>
</div>
<br>


## Content List
- [Collaboration](#collaboration)
  - [Small Models Enhance LLMs](#sms-enhance-llms)
    - [Data Curation](#data-curation)
      - [Curating Pre-training Data](#curating-pre-training-data)
      - [Curating Fine-Tuning Data](#curating-fine-tuning-data)
      - [Weak-to-Strong Paradigm](#weak-to-strong-paradigm)
    - [Augmented Reasoning](#augmented-reasoning)
      - [Retrieval Augmented Generation](#retrieval-augmented-generation)
      - [Domain Adaptation](#domain-adaptation)
      - [Prompt Engineering](#prompt-engineering)
      - [Deficiency Repair](#deficiency-repair)
    - [Efficient Inference](#efficient-inference)
      - [Model Cascading](#model-cascading)
      - [Model Routing](#model-routing)
      - [Speculative Decoding](#speculative-decoding)
    - [Evaluating LLMs](#evaluating-llms)
  - [LLMs Enhance Small Models](#llms-enhance-sms)
    - [Full Data Synthesis](#full-data-synthesis)
    - [Rationale Distillation](#rationale-distillation)
    - [Data Augmentation](#data-augmentation)
    - [Representation Distillation](#representation-distillation)
- [Competition and Complementarity](#competition)
  - [Computation-constrained Environment](#computation-constrained-environment)
    - [Edge Computing](#edge-computing)
    - [Low-Latency Computing](#low-latency-computing)
  - [Task-specific Environment](#task-specific-environment)
    - [Domain-Specific Tasks](#domain-specific-tasks)
    - [Low-Resource Languages](#low-resource-languages)
    - [Tabular Reasoning](#tabular-reasoning)
    - [Short Text Tasks](#short-text-tasks)
    - [Other Specialized Tasks](#other-specialized-tasks)
  - [Interpretability-required Environment](#interpretability-required-environment)
- [Open Challenges for Small Models](#open-challenges-for-small-models)
  - [Reliable Small Models](#reliable-small-models)
  - [Open-world Model Collaboration](#open-world-model-collaboration)
  - [Trustworthy Small Evaluators](#trustworthy-small-evaluators)
  - [Agentic Small Models](#agentic-small-models)


# Collaboration <a name="collaboration"></a>

## Small Models Enhance LLMs <a name="sms-enhance-llms"></a>

### Data Curation <a name="data-curation"></a>

#### Curating Pre-training Data <a name="curating-pre-training-data"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Data selection for language models via importance resampling</td>
    <td>Data Selection</td>
    <td><a href="https://arxiv.org/abs/2302.03169">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/p-lambda/dsir">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>When Less is More: Investigating Data Pruning for Pretraining LLMs at Scale</td>
    <td>Data Selection</td>
    <td><a href="https://arxiv.org/abs/2309.04564">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data</td>
    <td>Data Selection</td>
    <td><a href="https://aclanthology.org/2020.lrec-1.494/">
      <img src="https://img.shields.io/badge/PDF-LREC 2020-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/facebookresearch/cc_net">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge">
   </a> </td>
  </tr>
  <tr>
    <td>QuRating: Selecting High-Quality Data for Training Language Models</td>
    <td>Data Selection</td>
    <td><a href="https://arxiv.org/abs/2402.09739">
      <img src="https://img.shields.io/badge/PDF-ICML 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/princeton-nlp/QuRating">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge">
   </a> </td>
  </tr>
  <tr>
    <td>D4: Improving LLM Pretraining via Document De-Duplication and Diversification</td>
    <td>Data Selection</td>
    <td><a href="https://arxiv.org/abs/2308.12284">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data, and Web Data Only</td>
    <td>Data Selection</td>
    <td><a href="https://openreview.net/forum?id=kM5eGcdCzq">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Toxicity of the Commons: Curating Open-Source Pre-Training Data</td>
    <td>Toxicity Filtering</td>
    <td><a href="https://arxiv.org/abs/2410.22587">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Pleias/toxic-commons">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Tiny-Toxic-Detector: A compact transformer-based model for toxic content detection</td>
    <td>Toxicity Filtering</td>
    <td><a href="https://arxiv.org/abs/2409.02114">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Detecting Personal Information in Training Corpora: an Analysis</td>
    <td>Privacy Filtering</td>
    <td><a href="https://aclanthology.org/2023.trustnlp-1.18/">
      <img src="https://img.shields.io/badge/PDF-TrustNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Selective Pre-training for Private Fine-tuning</td>
    <td>Privacy Filtering</td>
    <td><a href="https://openreview.net/forum?id=y3u8OpPHxz">
      <img src="https://img.shields.io/badge/PDF-TMLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale</td>
    <td>Data Selection</td>
    <td><a href="https://openreview.net/forum?id=n6SCkn2QaG">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/huggingface/datatrove/blob/main/examples/fineweb.py">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>GlotLID: Language Identification for Low-Resource Languages</td>
    <td>Language Identification</td>
    <td><a href="https://aclanthology.org/2023.findings-emnlp.410/">
      <img src="https://img.shields.io/badge/PDF-Findings EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/cisnlp/GlotLID">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>An Open Dataset and Model for Language Identification</td>
    <td>Language Identification</td>
    <td><a href="https://aclanthology.org/2023.acl-short.75/">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/laurieburchell/open-lid-dataset">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Scaling Neural Machine Translation to 200 Languages</td>
    <td>Language Identification</td>
    <td><a href="https://doi.org/10.1038/s41586-024-07335-x">
      <img src="https://img.shields.io/badge/PDF-Nature 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/facebookresearch/fairseq/tree/nllb">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language</td>
    <td>Language Identification</td>
    <td><a href="https://arxiv.org/abs/2506.20920">
      <img src="https://img.shields.io/badge/PDF-COLM 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/huggingface/fineweb-2">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>HPLT 3.0: Very Large-Scale Multilingual Resources for LLM and MT. Mono-and Bi-lingual Data, Multilingual Evaluation, and Pre-Trained Models</td>
    <td>Language Identification</td>
    <td><a href="https://arxiv.org/abs/2511.01066">
      <img src="https://img.shields.io/badge/PDF-arXiv 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining</td>
    <td>Data Reweighting</td>
    <td><a href="https://arxiv.org/abs/2305.10429">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/sangmichaelxie/doremi">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge">
   </a> </td>
  </tr>
  <tr>
    <td>AutoScale: Automatic Prediction of Compute-optimal Data Composition for Training LLMs</td>
    <td>Data Reweighting</td>
    <td><a href="https://arxiv.org/abs/2407.20177">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Data Mixing Agent: Learning to Re-weight Domains for Continual Pre-training</td>
    <td>Data Reweighting</td>
    <td><a href="https://arxiv.org/abs/2507.15640">
      <img src="https://img.shields.io/badge/PDF-arXiv 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Self-Influence Guided Data Reweighting for Language Model Pre-training</td>
    <td>Data Reweighting</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.125/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

#### Curating Fine-Tuning Data <a name="curating-fine-tuning-data"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Take the Essence and Discard the Dross: A Rethinking on Data Selection for Fine-Tuning Large Language Models</td>
    <td>Task-Specific Data Selection</td>
    <td><a href="https://aclanthology.org/2025.naacl-long.336/">
      <img src="https://img.shields.io/badge/PDF-NAACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/tREeFrOGcoder/TEDD-Ranker">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Data Whisperer: Efficient Data Selection for Task-Specific LLM Fine-Tuning via Few-Shot In-Context Learning</td>
    <td>Task-Specific Data Selection</td>
    <td><a href="https://aclanthology.org/2025.acl-long.1135/">
      <img src="https://img.shields.io/badge/PDF-ACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/gszfwsb/Data-Whisperer">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>LESS: Selecting Influential Data for Targeted Instruction Tuning</td>
    <td>Task-Specific Data Selection</td>
    <td><a href="https://arxiv.org/abs/2402.04333">
      <img src="https://img.shields.io/badge/PDF-ICML 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/princeton-nlp/LESS">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>LIMA: Less Is More for Alignment</td>
    <td>Alignment Data</td>
    <td><a href="https://openreview.net/forum?id=KBMOKmX2he">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>The Flan Collection: Designing Data and Methods for Effective Instruction Tuning</td>
    <td>Alignment Data</td>
    <td><a href="https://proceedings.mlr.press/v202/longpre23a.html">
      <img src="https://img.shields.io/badge/PDF-ICML 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/google-research/FLAN">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>DELIFT: Data Efficient Language Model Instruction Fine-Tuning</td>
    <td>Alignment Data</td>
    <td><a href="https://openreview.net/forum?id=Fty0wTcemV">
      <img src="https://img.shields.io/badge/PDF-ICLR 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>MoDS: Model-oriented Data Selection for Instruction Tuning</td>
    <td>Alignment Data</td>
    <td><a href="https://arxiv.org/abs/2311.15653">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/CASIA-LM/MoDS">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>What Makes Good Data for Alignment? A Comprehensive Study of Automatic Data Selection in Instruction Tuning</td>
    <td>Alignment Data</td>
    <td><a href="https://openreview.net/forum?id=BTKAeLqLMw">
      <img src="https://img.shields.io/badge/PDF-ICLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/hkust-nlp/deita">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
</table>

#### Weak-to-Strong Paradigm <a name="weak-to-strong-paradigm"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision</td>
    <td>Data Annotation</td>
    <td><a href="https://arxiv.org/abs/2312.09390">
      <img src="https://img.shields.io/badge/PDF-ICML 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/openai/weak-to-strong">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Co-Supervised Learning: Improving Weak-to-Strong Generalization with Hierarchical Mixture of Experts</td>
    <td>Data Annotation</td>
    <td><a href="https://arxiv.org/abs/2402.15505">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/yuejiangliu/csl">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Improving Weak-to-Strong Generalization with Reliability-Aware Alignment</td>
    <td>Data Annotation</td>
    <td><a href="https://arxiv.org/abs/2406.19032">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Irenehere/ReliableAlignment">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Debate Helps Weak-to-Strong Generalization</td>
    <td>Data Annotation</td>
    <td><a href="https://doi.org/10.1609/aaai.v39i26.34952">
      <img src="https://img.shields.io/badge/PDF-AAAI 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Vision Superalignment: Weak-to-Strong Generalization for Vision Foundation Models
</td>
    <td>Data Annotation</td>
    <td><a href="https://arxiv.org/abs/2402.03749">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/ggjy/vision_weak_to_strong">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Weak-to-Strong Search: Align Large Language Models via Searching over Small Language Models</td>
    <td>Test-Time Alignment</td>
    <td><a href="https://arxiv.org/abs/2405.19262">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/ZHZisZZ/weak-to-strong-search">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Aligner: Efficient Alignment by Learning to Correct</td>
    <td>Test-Time Alignment</td>
    <td><a href="https://arxiv.org/abs/2402.02416">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Aligner2024/aligner">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Theoretical Analysis of Weak-to-Strong Generalization
</td>
    <td>Theoretical Analysis</td>
    <td><a href="https://arxiv.org/abs/2405.16043">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
</tr>
</table>

### Augmented Reasoning <a name="augmented-reasoning"></a>

#### Retrieval Augmented Generation <a name="retrieval-augmented-generation"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Retrieval-augmented generation for large language models: A survey</td>
    <td>Survey</td>
    <td><a href="https://arxiv.org/abs/2312.10997">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Tongji-KGLLM/RAG-Survey">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks</td>
    <td>Textual Documents</td>
    <td><a href="https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2020-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Retrieval Augmentation Reduces Hallucination in Conversation</td>
    <td>Textual Documents</td>
    <td><a href="https://aclanthology.org/2021.findings-emnlp.320/">
      <img src="https://img.shields.io/badge/PDF-Findings EMNLP 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions</td>
    <td>Textual Documents</td>
    <td><a href="https://aclanthology.org/2023.acl-long.557/">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/stonybrooknlp/ircot">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection</td>
    <td>Textual Documents</td>
    <td><a href="https://openreview.net/forum?id=hSyW5go0v8">
      <img src="https://img.shields.io/badge/PDF-ICLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/AkariAsai/self-rag">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Cross-Lingual Retrieval Augmented Prompt for Low-Resource Languages</td>
    <td>Textual Documents</td>
    <td><a href="https://aclanthology.org/2023.findings-acl.528/">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Retrieval-Augmented Machine Translation with Unstructured Knowledge</td>
    <td>Textual Documents</td>
    <td><a href="https://aclanthology.org/2025.findings-emnlp.313/">
      <img src="https://img.shields.io/badge/PDF-Findings EMNLP 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/krystalan/RAGtrans">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Benchmarking Retrieval-Augmented Generation for Medicine</td>
    <td>Textual Documents</td>
    <td><a href="https://aclanthology.org/2024.findings-acl.372/">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>DISC-LawLLM: Fine-tuning Large Language Models for Intelligent Legal Services</td>
    <td>Textual Documents</td>
    <td><a href="https://arxiv.org/abs/2309.11325">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/FudanDISC/DISC-LawLLM">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>The Probabilistic Relevance Framework: BM25 and Beyond</td>
    <td>Sparse Retrieval</td>
    <td><a href="https://doi.org/10.1561/1500000019">
      <img src="https://img.shields.io/badge/PDF-FnT IR 2009-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Unsupervised Dense Information Retrieval with Contrastive Learning</td>
    <td>Dense Retrieval</td>
    <td><a href="https://openreview.net/forum?id=jKN1pXi7b0">
      <img src="https://img.shields.io/badge/PDF-TMLR 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/facebookresearch/contriever">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>KnowledGPT: Enhancing Large Language Models with Retrieval and Storage Access on Knowledge Bases</td>
    <td>Structured Knowledge</td>
    <td><a href="https://arxiv.org/abs/2308.11761">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>End-to-End Table Question Answering via Retrieval-Augmented Generation</td>
    <td>Structured Knowledge</td>
    <td><a href="https://arxiv.org/abs/2203.16714">
      <img src="https://img.shields.io/badge/PDF-arXiv 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>StructGPT: A General Framework for Large Language Model to Reason over Structured Data</td>
    <td>Structured Knowledge</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.574/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/RUCAIBox/StructGPT">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>DocPrompting: Generating Code by Retrieving the Docs </td>
    <td>Codes</td>
    <td><a href="https://openreview.net/forum?id=ZTCxT2t2Ru">
      <img src="https://img.shields.io/badge/PDF-ICLR 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/shuyanzhou/docprompting">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Toolformer: Language Models Can Teach Themselves to Use Tools </td>
    <td>Tools</td>
    <td><a href="https://openreview.net/forum?id=Yacmpz84TH">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/conceptofmind/toolformer">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Retrieval-Augmented Multimodal Language Modeling</td>
    <td>Images</td>
    <td><a href="https://arxiv.org/abs/2211.12561">
      <img src="https://img.shields.io/badge/PDF-ICML 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
</table>

#### Domain Adaptation <a name="domain-adaptation"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>CombLM: Adapting Black-Box Language Models through Small Fine-Tuned Models</td>
    <td>White-box Domain Adaptation</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.180">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Inference-Time Policy Adapters (IPA): Tailoring Extreme-Scale LMs without Fine-tuning</td>
    <td>White-box Domain Adaptation</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.424/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/GXimingLu/IPA">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Tuning Language Models by Proxy</td>
    <td>White-box Domain Adaptation</td>
    <td><a href="https://arxiv.org/abs/2401.08565">
      <img src="https://img.shields.io/badge/PDF-COLM 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/alisawuffles/proxy-tuning">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Improving the Domain Adaptation of Retrieval Augmented Generation (RAG) Models for Open Domain Question Answering</td>
    <td>Black-box Domain Adaptation</td>
    <td><a href="https://aclanthology.org/2023.tacl-1.1/">
      <img src="https://img.shields.io/badge/PDF-TACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>REPLUG: Retrieval-Augmented Black-Box Language Models</td>
    <td>Black-box Domain Adaptation</td>
    <td><a href="https://aclanthology.org/2024.naacl-long.463/">
      <img src="https://img.shields.io/badge/PDF-NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Knowledge Card: Filling LLMs' Knowledge Gaps with Plug-in Specialized Language Models</td>
    <td>Black-box Domain Adaptation</td>
    <td><a href="https://arxiv.org/abs/2305.09955">
      <img src="https://img.shields.io/badge/PDF-ICLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/BunsenFeng/Knowledge_Card">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>BLADE: Enhancing Black-box Large Language Models with Small Domain-Specific Models</td>
    <td>Black-box Domain Adaptation</td>
    <td><a href="https://arxiv.org/abs/2403.18365">
      <img src="https://img.shields.io/badge/PDF-AAAI 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>MedAdapter: Efficient Test‐Time Adaptation of Large Language Models Towards Medical Reasoning</td>
    <td>Black-box Domain Adaptation</td>
    <td><a href="https://aclanthology.org/2024.emnlp-main.1244/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/wshi83/MedAdapter">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

#### Prompt Engineering <a name="prompt-engineering"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>UPRISE: Universal Prompt Retrieval for Improving Zero-Shot Evaluation</td>
    <td>Retrieving Prompts</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.758/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/microsoft/LMOps">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Small Language Models Fine-tuned to Coordinate Larger Language Models improve Complex Reasoning</td>
    <td>Decomposing Complex Problems</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.225/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/LCS2-IIITD/DaSLaM">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Small Models are Valuable Plug-ins for Large Language Models</td>
    <td>Generating Pseudo Labels</td>
    <td><a href="https://arxiv.org/abs/2305.08848">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/JetRunner/SuperICL">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Can Small Language Models Help Large Language Models Reason Better?: LM-Guided Chain-of-Thought</td>
    <td>Generating Pseudo Labels</td>
    <td><a href="https://aclanthology.org/2024.lrec-main.252/">
      <img src="https://img.shields.io/badge/PDF-COLING 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>CaLM: Contrasting Large and Small Language Models to Verify Grounded Generation
</td>
    <td>Generating Feedback</td>
    <td><a href="https://arxiv.org/abs/2406.05365">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Small Language Models Improve Giants by Rewriting Their Outputs</td>
    <td>Generating Feedback</td>
    <td><a href="https://aclanthology.org/2024.eacl-long.165/">
      <img src="https://img.shields.io/badge/PDF-EACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/GeorgeVern/lmcor">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

#### Deficiency Repair <a name="deficiency-repair"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Contrastive Decoding: Open-ended Text Generation as Optimization</td>
    <td>Reducing Repeated Texts</td>
    <td><a href="https://aclanthology.org/2023.acl-long.687/">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/XiangLi1999/ContrastiveDecoding">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Alleviating Hallucinations of Large Language Models through Induced Hallucinations</td>
    <td>Mitigating Hallucinations</td>
    <td><a href="https://arxiv.org/abs/2312.15710">
      <img src="https://img.shields.io/badge/PDF-Findings NAACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Mitigating Hallucinations and Off-target Machine Translation with Source-Contrastive and Language-Contrastive Decoding</td>
    <td>Mitigating Hallucinations</td>
    <td><a href="https://aclanthology.org/2024.eacl-short.4/">
      <img src="https://img.shields.io/badge/PDF-EACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/ZurichNLP/ContraDecode">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Contrastive Decoding Improves Reasoning in Large Language Models</td>
    <td>Augmenting Reasoning Capabilities</td>
    <td><a href="https://arxiv.org/abs/2309.09117">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>CoGenesis: A Framework Collaborating Large and Small Language Models for Secure Context-Aware Instruction Following</td>
    <td>Safeguarding Privacy</td>
    <td><a href="https://arxiv.org/abs/2403.03129">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Mimicking Word Embeddings using Subword RNNs</td>
    <td>Out-Of-Vocabulary Words</td>
    <td><a href="https://aclanthology.org/D17-1010/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2017-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/yuvalpinter/mimick">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Imputing Out-of-Vocabulary Embeddings with LOVE Makes LanguageModels Robust with Little Cost</td>
    <td>Out-Of-Vocabulary Words</td>
    <td><a href="https://arxiv.org/abs/2305.08848">
      <img src="https://img.shields.io/badge/PDF-ACL 2022-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/tigerchen52/LOVE">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Small Agent Can Also Rock! Empowering Small Language Models as Hallucination Detector</td>
    <td>Hallucinations</td>
    <td><a href="https://arxiv.org/abs/2406.11277/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/RUCAIBox/HaluAgent">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Reconfidencing LLMs from the Grouping Loss Perspective</td>
    <td>Confidence Calibration</td>
    <td><a href="https://arxiv.org/abs/2402.04957">
      <img src="https://img.shields.io/badge/PDF-Findings EMNLP 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
</table>

### Efficient Inference <a name="efficient-inference"></a>

#### Model Cascading <a name="model-cascading"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Query-Level Uncertainty in Large Language Models</td>
    <td>Confidence-based</td>
    <td><a href="https://openreview.net/forum?id=11QZITAMUO">
      <img src="https://img.shields.io/badge/PDF-ICLR 2026-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/tigerchen52/query_level_uncertainty">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Data Shunt: Collaboration of Small and Large Models for Lower Costs and Better Performance</td>
    <td>Confidence-based</td>
    <td><a href="https://ojs.aaai.org/index.php/AAAI/article/view/29003">
      <img src="https://img.shields.io/badge/PDF-AAAI 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Anfeather/Data-Shunt">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Learning to Cascade: Confidence Calibration for Improving the Accuracy and Computational Cost of Cascade Inference Systems</td>
    <td>Confidence-based</td>
    <td><a href="https://arxiv.org/abs/2104.09286">
      <img src="https://img.shields.io/badge/PDF-AAAI 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Efficient Edge Inference by Selective Query</td>
    <td>Quality-based</td>
    <td><a href="https://openreview.net/forum?id=jpR98ZdIm2q">
      <img src="https://img.shields.io/badge/PDF-ICLR 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/anilkagak2/Hybrid_Models">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance</td>
    <td>Quality-based</td>
    <td><a href="https://arxiv.org/abs/2305.05176">
      <img src="https://img.shields.io/badge/PDF-TMLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
<td>FrugalML: How to use ML Prediction APIs more accurately and cheaply</td>
    <td>Quality-based</td>
    <td><a href="https://proceedings.neurips.cc/paper/2020/hash/789ba2ae4d335e8a2ad283a3f7effced-Abstract.html">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2020-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/lchen001/FrugalML">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>IDK Cascades: Fast Deep Learning by Learning not to Overthink</td>
    <td>Cost-aware</td>
    <td><a href="http://auai.org/uai2018/proceedings/papers/212.pdf">
      <img src="https://img.shields.io/badge/PDF-UAI 2018-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Cascade-Aware Training of Language Models</td>
    <td>Cost-aware</td>
    <td><a href="https://arxiv.org/abs/2406.00060">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Efficient Contextual LLM Cascades through Budget-Constrained Policy Learning</td>
    <td>Cost-aware</td>
    <td><a href="https://arxiv.org/abs/2404.13082">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
<td>AutoMix: Automatically Mixing Language Models</td>
    <td>Agreement-based</td>
    <td><a href="https://arxiv.org/abs/2310.12963">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/automix-llm/automix">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
<td>Model Cascading: Towards Jointly Improving Efficiency and Accuracy of NLP Systems</td>
    <td>Model Cascading</td>
    <td><a href="https://aclanthology.org/2022.emnlp-main.756/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
</tr>
</table>

#### Model Routing <a name="model-routing"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>CP-Router: An Uncertainty-Aware Router Between LLM and LRM</td>
    <td>Training-free Router</td>
    <td><a href="https://doi.org/10.1609/aaai.v40i39.40589">
      <img src="https://img.shields.io/badge/PDF-AAAI 2026-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Smoothie: Label Free Language Model Routing</td>
    <td>Training-free Router</td>
    <td><a href="https://openreview.net/forum?id=pPSWHsgqRp">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>TagRouter: Learning Route to LLMs through Tags for Open-Domain Text Generation Tasks</td>
    <td>Training-free Router</td>
    <td><a href="https://aclanthology.org/2025.findings-acl.1110/">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
<td>Routing to the Expert: Efficient Reward-guided Ensemble of Large Language Models</td>
    <td>Training-required Router</td>
    <td><a href="https://aclanthology.org/2024.naacl-long.109/">
      <img src="https://img.shields.io/badge/PDF-NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
</tr>
  <tr>
<td>Tryage: Real-time, intelligent Routing of User Prompts to Large Language Models</td>
    <td>Training-required Router</td>
    <td><a href="https://arxiv.org/abs/2308.11601">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
</tr>
  <tr>
<td>OrchestraLLM: Efficient Orchestration of Language Models for Dialogue State Tracking</td>
    <td>Training-required Router</td>
    <td><a href="https://aclanthology.org/2024.naacl-long.79/">
      <img src="https://img.shields.io/badge/PDF-NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
</tr>
  <tr>
    <td>RouteLLM: Learning to Route LLMs with Preference Data</td>
    <td>Training-required Router</td>
    <td><a href="https://arxiv.org/abs/2406.18665">
      <img src="https://img.shields.io/badge/PDF-ICLR 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/lm-sys/RouteLLM">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Fly-Swat or Cannon? Cost-Effective Language Model Choice via Meta-Modeling</td>
    <td>Training-required Router</td>
    <td><a href="https://dl.acm.org/doi/10.1145/3616855.3635825">
      <img src="https://img.shields.io/badge/PDF-WSDM 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/epfl-dlab/forc">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing
</td>
    <td>Training-required Router</td>
    <td><a href="https://arxiv.org/abs/2404.14618">
      <img src="https://img.shields.io/badge/PDF-ICLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/m365-core/hybrid_llm_routing">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>LLM-BLENDER: Ensembling Large Language Models
with Pairwise Ranking and Generative Fusion
</td>
    <td>Training-required Router</td>
    <td><a href="https://arxiv.org/abs/2306.02561">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/yuchenlin/LLM-Blender">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>RouterBench: A Benchmark for Multi-LLM Routing System
</td>
    <td>Benchmark</td>
    <td><a href="https://arxiv.org/abs/2403.12031">
      <img src="https://img.shields.io/badge/PDF-ICML Workshop 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/withmartian/routerbench">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>Large Language Model Routing with Benchmark Datasets
</td>
    <td>Benchmark</td>
    <td><a href="https://arxiv.org/abs/2309.15789">
      <img src="https://img.shields.io/badge/PDF-COLM 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
</tr>
  <tr>
    <td>Empowering Edge Agents: A Systematic Analysis of Edge-Cloud Collaboration in LLM Agent Execution
</td>
    <td>Model Routing</td>
    <td><a href="https://arxiv.org/abs/2610.17816">
      <img src="https://img.shields.io/badge/PDF-arXiv 2026-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/OpenBMB/EC2-Bench">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
  <tr>
    <td>What Does a Token Cost? A Mixture-of-Agents Measurement of Sufficient Per-Token Compute
</td>
    <td>Model Routing</td>
    <td><a href="https://arxiv.org/abs/2610.02491">
      <img src="https://img.shields.io/badge/PDF-ICLR 2027-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/ZhixuDu/MoA4TokenVal">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
</tr>
</table>

#### Speculative Decoding <a name="speculative-decoding"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Fast Inference from Transformers via Speculative Decoding</td>
    <td>Speculative Decoding</td>
    <td><a href="https://arxiv.org/abs/2211.17192">
      <img src="https://img.shields.io/badge/PDF-ICML 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/feifeibear/LLMSpeculativeSampling">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding</td>
    <td>Speculative Decoding</td>
    <td><a href="https://arxiv.org/abs/2401.07851">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/hemingkx/SpeculativeDecodingPapers">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Accelerating Large Language Model Decoding with Speculative Sampling</td>
    <td>Speculative Decoding</td>
    <td><a href="https://arxiv.org/abs/2302.01318">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/hemingkx/SpeculativeDecodingPapers">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
</table>

### Evaluating LLMs <a name="evaluating-llms"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>BERTScore: Evaluating Text Generation with BERT</td>
    <td>Reference-based Evaluation</td>
    <td><a href="https://openreview.net/forum?id=SkeHuCVFDr">
      <img src="https://img.shields.io/badge/PDF-ICLR 2020-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Tiiiger/bert_score">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>BARTScore: Evaluating Generated Text as Text Generation</td>
    <td>Reference-based Evaluation</td>
    <td><a href="https://proceedings.neurips.cc/paper/2021/hash/e4d2b6e6fdeca3e60e0f1a62fee3d9dd-Abstract.html">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2021-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/neulab/BARTScore">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation</td>
    <td>Reference-free Evaluation</td>
    <td><a href="https://arxiv.org/abs/2302.09664">
      <img src="https://img.shields.io/badge/PDF-ICLR 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/lorenzkuhn/semantic_uncertainty">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Selfcheckgpt: Zero-resource black-box hallucination detection for generative large language models</td>
    <td>Reference-free Evaluation</td>
    <td><a href="https://arxiv.org/abs/2303.08896">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/potsawee/selfcheckgpt">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>ProxyLM: Predicting Language Model Performance on Multilingual Tasks via Proxy Models</td>
    <td>Reference-free Evaluation</td>
    <td><a href="https://arxiv.org/abs/2406.09334">
      <img src="https://img.shields.io/badge/PDF-Findings NAACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/davidanugraha/proxylm">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>A Survey on LLM-as-a-Judge</td>
    <td>LLM-as-a-Judge</td>
    <td><a href="https://arxiv.org/abs/2411.15594">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Judging the Judges: Evaluating Alignment and Vulnerabilities in LLMs-as-Judges</td>
    <td>LLM-as-a-Judge</td>
    <td><a href="https://aclanthology.org/2025.gem-1.33/">
      <img src="https://img.shields.io/badge/PDF-GEM 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>DRIFT: Detecting Representational Inconsistencies for Factual Truthfulness</td>
    <td>Hallucination Detection</td>
    <td><a href="https://arxiv.org/abs/2601.14210">
      <img src="https://img.shields.io/badge/PDF-arXiv 2026-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation</td>
    <td>Factuality</td>
    <td><a href="https://aclanthology.org/2023.emnlp-main.741/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/shmsw25/FActScore">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>SafetyBench: Evaluating the Safety of Large Language Models</td>
    <td>Safety</td>
    <td><a href="https://aclanthology.org/2024.acl-long.830/">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/thu-coai/SafetyBench">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

## LLMs Enhance Small Models <a name="llms-enhance-sms"></a>

### Full Data Synthesis <a name="full-data-synthesis"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>ZeroGen: Efficient Zero-shot Learning via Dataset Generation</td>
    <td>Training Data Generation</td>
    <td><a href="https://aclanthology.org/2022.emnlp-main.801/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/HKUNLP/ZeroGen">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Generating Training Data with Language Models: Towards Zero-Shot Language Understanding</td>
    <td>Training Data Generation</td>
    <td><a href="https://arxiv.org/abs/2202.04538">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/yumeng5/SuperGen">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Increasing Diversity While Maintaining Accuracy: Text Data Generation with Large Language Models and Human Interventions</td>
    <td>Training Data Generation</td>
    <td><a href="https://arxiv.org/abs/2306.04140">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Synthetic Data Generation with Large Language Models for Text Classification: Potential and Limitations</td>
    <td>Training Data Generation</td>
    <td><a href="https://arxiv.org/abs/2310.07849">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Does Synthetic Data Generation of LLMs Help Clinical Text Mining?</td>
    <td>Training Data Generation</td>
    <td><a href="https://arxiv.org/abs/2303.04360">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Exploiting Asymmetry for Synthetic Training Data Generation: SynthIE and the Case of Information Extraction</td>
    <td>Training Data Generation</td>
    <td><a href="https://arxiv.org/abs/2303.04132">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/epfl-dlab/SynthIE">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>ToxiGen: A Large-Scale Machine-Generated Dataset for Adversarial and Implicit Hate Speech Detection</td>
    <td>Training Data Generation</td>
    <td><a href="https://aclanthology.org/2022.acl-long.234/">
      <img src="https://img.shields.io/badge/PDF-ACL 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/microsoft/toxigen">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>CodecLM: Aligning Language Models with Tailored Synthetic Data</td>
    <td>Alignment Data Generation</td>
    <td><a href="https://arxiv.org/abs/2404.05875">
      <img src="https://img.shields.io/badge/PDF-Findings NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Learning to Generate Instruction Tuning Datasets for Zero-Shot Task Adaptation</td>
    <td>Alignment Data Generation</td>
    <td><a href="https://aclanthology.org/2024.findings-acl.748/">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/BatsResearch/bonito">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

### Rationale Distillation <a name="rationale-distillation"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Explanations from Large Language Models Make Small Reasoners Better</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://arxiv.org/abs/2210.06726">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Distilling Step-by-Step! Outperforming Larger Language Models
with Less Training Data and Smaller Model Sizes</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://arxiv.org/abs/2305.02301">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/google-research/distilling-step-by-step">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Distilling Reasoning Capabilities into Smaller Language Models</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://aclanthology.org/2023.findings-acl.441/">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/kumar-shridhar/Distiiling-LM">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Teaching Small Language Models to Reason</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://aclanthology.org/2023.acl-short.151/">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Symbolic Chain-of-Thought Distillation: Small Models Can Also "Think" Step-by-Step
</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://arxiv.org/abs/2306.14050">
      <img src="https://img.shields.io/badge/PDF-ACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/liunian-harold-li/scotd">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a>  </td>
  </tr>
  <tr>
    <td>Specializing Smaller Language Models towards Multi-Step Reasoning</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://arxiv.org/abs/2301.12726">
      <img src="https://img.shields.io/badge/PDF-ICML 2023-10868" alt="PDF Badge">
      </a></td>
    <td>  </td>
  </tr>
  <tr>
    <td>TinyLLM: Learning a Small Student from Multiple Large Language Models
</td>
    <td>Chain-Of-Thought Distillation</td>
    <td><a href="https://arxiv.org/abs/2402.04616">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Lion: Adversarial Distillation of Proprietary Large Language Models</td>
    <td>Instruction Following Distillation</td>
    <td><a href="https://arxiv.org/abs/2305.12870">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/YJiangcm/Lion">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Selective Reflection-Tuning: Student-Selected Data Recycling for LLM Instruction-Tuning</td>
    <td>Instruction Following Distillation</td>
    <td><a href="https://arxiv.org/abs/2402.10110">
      <img src="https://img.shields.io/badge/PDF-ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> <a href="https://github.com/tianyi-lab/Reflection_Tuning">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Teaching Small Language Models Reasoning through Counterfactual Distillation</td>
    <td>Counterfactual Distillation</td>
    <td><a href="https://aclanthology.org/2024.emnlp-main.333/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>PaD: Program-aided Distillation Can Teach Small Models Reasoning Better than Chain-of-thought Fine-tuning</td>
    <td>Structured Reasoning Distillation</td>
    <td><a href="https://aclanthology.org/2024.naacl-long.142/">
      <img src="https://img.shields.io/badge/PDF-NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/Xuekai-Zhu/pad">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Reasoning Scaffolding: Distilling the Flow of Thought from LLMs</td>
    <td>Structured Reasoning Distillation</td>
    <td><a href="https://arxiv.org/abs/2509.23619">
      <img src="https://img.shields.io/badge/PDF-arXiv 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

### Data Augmentation <a name="data-augmentation"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Want To Reduce Labeling Cost? GPT-3 Can Help</td>
    <td>Generating Pseudo Labels</td>
    <td><a href="https://aclanthology.org/2021.findings-emnlp.354/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Self-Guided Noise-Free Data Generation for Efficient Zero-Shot Learning</td>
    <td>Generating Pseudo Labels</td>
    <td><a href="https://arxiv.org/abs/2205.12679">
      <img src="https://img.shields.io/badge/PDF-ICLR 2023-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Improving data augmentation for low resource speech-to-text translation with diverse paraphrasing</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://www.sciencedirect.com/science/article/abs/pii/S0893608022000260">
      <img src="https://img.shields.io/badge/PDF-NN 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Paraphrasing with Large Language Models</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://aclanthology.org/D19-5623/">
      <img src="https://img.shields.io/badge/PDF-NGT 2019-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Query Rewriting for Retrieval-Augmented Large Language Models</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://arxiv.org/abs/2305.14283">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/xbmxb/RAG-query-rewriting">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>LLMvsSmall Model? Large Language Model Based Text Augmentation Enhanced Personality Detection Model</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://arxiv.org/abs/2403.07581">
      <img src="https://img.shields.io/badge/PDF-AAAI 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Data Augmentation for Intent Classification with Off-the-shelf Large Language Models</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://aclanthology.org/2022.nlp4convai-1.5/">
      <img src="https://img.shields.io/badge/PDF-NLP4ConvAI 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/ServiceNow/data-augmentation-with-llms">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Weakly Supervised Data Augmentation Through Prompting for Dialogue Understanding</td>
    <td>Increasing Data Diversity</td>
    <td><a href="https://arxiv.org/abs/2210.14169">
      <img src="https://img.shields.io/badge/PDF-SyntheticData4ML 2022-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
  <tr>
    <td>Data Augmentation using LLMs: Data Perspectives, Learning Paradigms and Challenges</td>
    <td>Data Augmentation</td>
    <td><a href="https://aclanthology.org/2024.findings-acl.97/">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>An Empirical Survey of Data Augmentation for Limited Data Learning in NLP</td>
    <td>Data Augmentation</td>
    <td><a href="https://aclanthology.org/2023.tacl-1.12/">
      <img src="https://img.shields.io/badge/PDF-TACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

### Representation Distillation <a name="representation-distillation"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Distilling the Knowledge in a Neural Network</td>
    <td>Logits</td>
    <td><a href="https://arxiv.org/abs/1503.02531">
      <img src="https://img.shields.io/badge/PDF-arXiv 2015-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>MiniLLM: Knowledge Distillation of Large Language Models</td>
    <td>Logits</td>
    <td><a href="https://arxiv.org/abs/2306.08543">
      <img src="https://img.shields.io/badge/PDF-ICLR 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/microsoft/LMOps/tree/main/minillm">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>From Knowledge Distillation to Self-Knowledge Distillation: A Unified Approach with Normalized Loss and Customized Soft Labels</td>
    <td>Logits</td>
    <td><a href="https://arxiv.org/abs/2303.13005">
      <img src="https://img.shields.io/badge/PDF-ICCV 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/yzd-v/cls_KD">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter</td>
    <td>Intermediate Features</td>
    <td><a href="https://arxiv.org/abs/1910.01108">
      <img src="https://img.shields.io/badge/PDF-arXiv 2019-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers</td>
    <td>Intermediate Features</td>
    <td><a href="https://arxiv.org/abs/2206.01861">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2022-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/microsoft/DeepSpeed">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>Less is More: Task-aware Layer-wise Distillation for Language Model Compression</td>
    <td>Intermediate Features</td>
    <td><a href="https://arxiv.org/abs/2210.01351">
      <img src="https://img.shields.io/badge/PDF-ICML 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/cliang1453/task-aware-distillation">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a></td>
  </tr>
  <tr>
    <td>LLM-QAT: Data-Free Quantization Aware Training for Large Language Models</td>
    <td>Intermediate Features</td>
    <td><a href="https://arxiv.org/abs/2305.17888">
      <img src="https://img.shields.io/badge/PDF-Findings ACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td></td>
  </tr>
</table>

# Competition and Complementarity <a name="competition"></a>

## Computation-constrained Environment <a name="computation-constrained-environment"></a>

### Edge Computing <a name="edge-computing"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>An empirical analysis and resource footprint study of deploying large language models on edge devices</td>
    <td>Edge Deployment</td>
    <td><a href="https://doi.org/10.1145/3603287.3651205">
      <img src="https://img.shields.io/badge/PDF-ACMSE 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/nobeldhar/llm-edge-footprint">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone</td>
    <td>On-device Models</td>
    <td><a href="https://arxiv.org/abs/2404.14219">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies</td>
    <td>On-device Models</td>
    <td><a href="https://openreview.net/forum?id=3X2L2TFr0f">
      <img src="https://img.shields.io/badge/PDF-COLM 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/OpenBMB/MiniCPM">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Gemma 2: Improving Open Language Models at a Practical Size</td>
    <td>On-device Models</td>
    <td><a href="https://arxiv.org/abs/2408.00118">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Demystifying Small Language Models for Edge Deployment</td>
    <td>Edge Deployment</td>
    <td><a href="https://aclanthology.org/2025.acl-long.718/">
      <img src="https://img.shields.io/badge/PDF-ACL 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Edge-First Language Model Inference: Models, Metrics, and Tradeoffs</td>
    <td>Edge Deployment</td>
    <td><a href="https://arxiv.org/abs/2505.16508">
      <img src="https://img.shields.io/badge/PDF-ICDCSW 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

### Low-Latency Computing <a name="low-latency-computing"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>MTEB: Massive Text Embedding Benchmark</td>
    <td>Embedding Benchmark</td>
    <td><a href="https://aclanthology.org/2023.eacl-main.148/">
      <img src="https://img.shields.io/badge/PDF-EACL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/embeddings-benchmark/mteb">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks</td>
    <td>Text Embeddings</td>
    <td><a href="https://aclanthology.org/D19-1410/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2019-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/huggingface/sentence-transformers">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Distillation and Refinement of Reasoning in Small Language Models for Document Re-ranking</td>
    <td>Information Retrieval</td>
    <td><a href="https://arxiv.org/abs/2504.03947">
      <img src="https://img.shields.io/badge/PDF-ICTIR 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Integrating small language models with retrieval-augmented generation in computing education: Key takeaways, setup, and practical insights</td>
    <td>Retrieval-Augmented Generation</td>
    <td><a href="https://doi.org/10.1145/3641554.3701844">
      <img src="https://img.shields.io/badge/PDF-SIGCSE TS 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

## Task-specific Environment <a name="task-specific-environment"></a>

### Domain-Specific Tasks <a name="domain-specific-tasks"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Do We Still Need Clinical Language Models?</td>
    <td>Biomedical</td>
    <td><a href="https://proceedings.mlr.press/v209/eric23a.html">
      <img src="https://img.shields.io/badge/PDF-CHIL 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/elehman16/clinical_llm">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification</td>
    <td>Text Classification</td>
    <td><a href="https://arxiv.org/abs/2406.08660">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>ChatGPT may Pass the Bar Exam Soon, but Has a Long Way to Go for the LexGLUE Benchmark</td>
    <td>Legal</td>
    <td><a href="https://arxiv.org/abs/2304.12202">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/coastalcph/zeroshot_lexglue">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

### Low-Resource Languages <a name="low-resource-languages"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Small models, big impact: Efficient corpus and graph-based adaptation of small multilingual language models for low-resource languages</td>
    <td>Low-Resource Languages</td>
    <td><a href="https://arxiv.org/abs/2502.10140">
      <img src="https://img.shields.io/badge/PDF-arXiv 2025-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/d-gurgurov/Knowledge-Driven-Adaptation-LLMs">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Improving Neural Machine Translation Models with Monolingual Data</td>
    <td>Machine Translation</td>
    <td><a href="https://aclanthology.org/P16-1009/">
      <img src="https://img.shields.io/badge/PDF-ACL 2016-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Pretraining Language Models Using Translationese</td>
    <td>Low-Resource Languages</td>
    <td><a href="https://aclanthology.org/2024.emnlp-main.334/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/meetdoshi90/TranslationesePretraining">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Multilingual Language Model Pretraining using Machine-translated Data</td>
    <td>Low-Resource Languages</td>
    <td><a href="https://aclanthology.org/2025.emnlp-main.1426/">
      <img src="https://img.shields.io/badge/PDF-EMNLP 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

### Tabular Reasoning <a name="tabular-reasoning"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Why do tree-based models still outperform deep learning on typical tabular data?</td>
    <td>Tabular Reasoning</td>
    <td><a href="https://proceedings.neurips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract-Datasets_and_Benchmarks.html">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

### Short Text Tasks <a name="short-text-tasks"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Sentiment Analysis in the Era of Large Language Models: A Reality Check</td>
    <td>Text Classification</td>
    <td><a href="https://aclanthology.org/2024.findings-naacl.246/">
      <img src="https://img.shields.io/badge/PDF-Findings NAACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/DAMO-NLP-SG/LLM-Sentiment">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Learning High-Quality and General-Purpose Phrase Representations</td>
    <td>Phrase Representation</td>
    <td><a href="https://aclanthology.org/2024.findings-eacl.66/">
      <img src="https://img.shields.io/badge/PDF-Findings EACL 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/tigerchen52/PEARL">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>A Lightweight Neural Model for Biomedical Entity Linking</td>
    <td>Entity Retrieval</td>
    <td><a href="https://arxiv.org/abs/2012.08844">
      <img src="https://img.shields.io/badge/PDF-AAAI 2021-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/tigerchen52/Biomedical-Entity-Linking">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

### Other Specialized Tasks <a name="other-specialized-tasks"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Smaller language models are better black-box machine-generated text detectors</td>
    <td>Machine-Generated Text Detection</td>
    <td><a href="https://arxiv.org/abs/2305.09859">
      <img src="https://img.shields.io/badge/PDF-arXiv 2023-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>FLAME: A small language model for spreadsheet formulas</td>
    <td>Spreadsheet Representation</td>
    <td><a href="https://arxiv.org/abs/2301.13779">
      <img src="https://img.shields.io/badge/PDF-AAAI 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Large Language Model Is Not a Good Few-shot Information Extractor, but a Good Reranker for Hard Samples!</td>
    <td>Information Extraction</td>
    <td><a href="https://aclanthology.org/2023.findings-emnlp.710/">
      <img src="https://img.shields.io/badge/PDF-Findings EMNLP 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/mayubo2333/LLM-IE">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
</table>

## Interpretability-required Environment <a name="interpretability-required-environment"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>The Mythos of Model Interpretability</td>
    <td>Interpretability</td>
    <td><a href="https://arxiv.org/abs/1606.03490">
      <img src="https://img.shields.io/badge/PDF-Queue 2018-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Explaining Explanations: An Overview of Interpretability of Machine Learning</td>
    <td>Interpretability</td>
    <td><a href="https://arxiv.org/abs/1806.00069">
      <img src="https://img.shields.io/badge/PDF-DSAA 2018-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Model Interpretability through the lens of Computational Complexity</td>
    <td>Interpretability</td>
    <td><a href="https://proceedings.neurips.cc/paper/2020/hash/b1adda14824f50ef24ff1c05bb66faf3-Abstract.html">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2020-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Simpler is better: Lifting interpretability-performance trade-off via automated feature engineering - ScienceDirect</td>
    <td>Interpretability</td>
    <td><a href="https://doi.org/10.1016/j.dss.2021.113556">
      <img src="https://img.shields.io/badge/PDF-DSS 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission</td>
    <td>Healthcare</td>
    <td><a href="https://doi.org/10.1145/2783258.2788613">
      <img src="https://img.shields.io/badge/PDF-KDD 2015-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>On the Current and Emerging Challenges of Developing Fair and Ethical AI Solutions in Financial Services</td>
    <td>Finance</td>
    <td><a href="https://arxiv.org/abs/2111.01306">
      <img src="https://img.shields.io/badge/PDF-ICAIF 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>The Need for Explainable AI (XAI) is Especially Crucial in the Law</td>
    <td>Law</td>
    <td><a href="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3975778">
      <img src="https://img.shields.io/badge/PDF-SSRN 2021-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

# Open Challenges for Small Models <a name="open-challenges-for-small-models"></a>

## Reliable Small Models <a name="reliable-small-models"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Scaling laws for neural language models</td>
    <td>Scaling Laws</td>
    <td><a href="https://arxiv.org/abs/2001.08361">
      <img src="https://img.shields.io/badge/PDF-arXiv 2020-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Emergent Abilities of Large Language Models</td>
    <td>Emergent Abilities</td>
    <td><a href="https://arxiv.org/abs/2206.07682">
      <img src="https://img.shields.io/badge/PDF-TMLR 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
  <tr>
    <td>Effect of scale on catastrophic forgetting in neural networks</td>
    <td>Catastrophic Forgetting</td>
    <td><a href="https://openreview.net/forum?id=GhVS8_yPeEa">
      <img src="https://img.shields.io/badge/PDF-ICLR 2022-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

## Open-world Model Collaboration <a name="open-world-model-collaboration"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face</td>
    <td>Heterogeneous Model Collaboration</td>
    <td><a href="https://openreview.net/forum?id=yHdTscY6Ci">
      <img src="https://img.shields.io/badge/PDF-NeurIPS 2023-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/microsoft/JARVIS">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Trans-Tokenization and Cross-lingual Vocabulary Transfers: Language Adaptation of LLMs for Low-Resource NLP</td>
    <td>Cross-Vocabulary Adaptation</td>
    <td><a href="https://arxiv.org/abs/2408.04303">
      <img src="https://img.shields.io/badge/PDF-COLM 2024-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

## Trustworthy Small Evaluators <a name="trustworthy-small-evaluators"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Llms-as-judges: a comprehensive survey on llm-based evaluation methods</td>
    <td>LLM-as-a-Judge</td>
    <td><a href="https://arxiv.org/abs/2412.05579">
      <img src="https://img.shields.io/badge/PDF-arXiv 2024-10868" alt="PDF Badge">
      </a></td>
    <td><a href="https://github.com/CSHaitao/Awesome-LLMs-as-Judges">
  <img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="PDF Badge"></a> </td>
  </tr>
  <tr>
    <td>Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge</td>
    <td>Judge Bias</td>
    <td><a href="https://openreview.net/forum?id=3GTtZFiajM">
      <img src="https://img.shields.io/badge/PDF-ICLR 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

## Agentic Small Models <a name="agentic-small-models"></a>

<table>
  <tr>
    <th>Title</th>
    <th>Topic</th>
    <th>Venue</th>
    <th>Code</th>
  </tr>
  <tr>
    <td>Small Language Models are the Future of Agentic AI</td>
    <td>Agentic Small Models</td>
    <td><a href="https://arxiv.org/abs/2506.02153">
      <img src="https://img.shields.io/badge/PDF-arXiv 2025-10868" alt="PDF Badge">
      </a></td>
    <td> </td>
  </tr>
</table>

## Citation


```
@article{chen2026rolesmallmodelsllm,
      title={What Is the Role of Small Models in the LLM Era?: A Survey},
      author={Lihu Chen and Gaël Varoquaux},
      journal={Computational Linguistics},
      year={2026},
      pages={1--43},
      doi={10.1162/COLI.a.652},
      url={https://doi.org/10.1162/COLI.a.652},
}
```
