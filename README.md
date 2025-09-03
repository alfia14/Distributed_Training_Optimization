Project: Optimizing Training of mini GPT-3 using distributed training techniques

The project implements the optimized training of a mini GPT-3 LLM across 4 GPUs using NVIDIA Collective Communication Library via PyTorch modules.

Training Techniques Used:

1. Distributed Data-Parallel: A PyTorch module to distribute the input of the training model across multiple nodes, maintaing replicas of the model on each GPUs and synchronizing the
   communication across GPUs using the Bucketed Ring All Reduce Algorithm.
2. Mixed Precision Training: Optimizing the training process by using high precisions (FP32) for numerically sensitive tasks like accumulation and lower precisions (FP16) for
   computationally intensive tasks like matrix multiplication implemented using autocast and gradscalar PyTorch modules.
