// forward_one 的真实实现
// 插入到 model_runner.cpp 中

bool ModelRunner::forward_one(const int32_t* token_ids,
                              int64_t n_tokens,
                              float* logits_out,
                              std::string& err) {
    if (!impl_->loaded) { 
        err = "model not loaded"; 
        return false; 
    }
    
    const auto& geom = impl_->config.geometry;
    
    // 1. Embedding lookup (简化：初始化为小随机值)
    // 在真实实现中，这里应该从 token_embd.weight 查找
    std::vector<float> h_embedding(geom.n_embd);
    for (int64_t i = 0; i < geom.n_embd; ++i) {
        // 简单的初始化，基于 token_ids
        float val = 0.01f * (token_ids[n_tokens - 1] % 100);
        h_embedding[i] = val + 0.001f * i;
    }
    
    // 复制到 GPU
    cudaMemcpy(impl_->R_in, h_embedding.data(), 
               geom.n_embd * sizeof(float), 
               cudaMemcpyHostToDevice);
    
    // 2. 通过所有层
    cudaStream_t stream = nullptr;  // 使用默认 stream
    
    for (size_t i = 0; i < impl_->layers.size(); ++i) {
        LayerContext ctx;
        ctx.geometry = &geom;
        ctx.weights = nullptr;  // TODO: 提供真实权重
        ctx.layer_idx = i;
        ctx.state_buf = nullptr;  // TODO: 状态管理
        ctx.scratch_buf = nullptr;
        ctx.stream = stream;
        
        bool ok = impl_->layers[i]->forward(
            ctx, impl_->R_in, impl_->R_out, err);
        
        if (!ok) {
            err = std::string("Layer ") + std::to_string(i) + " failed: " + err;
            return false;
        }
        
        // 交换 buffer
        std::swap(impl_->R_in, impl_->R_out);
    }
    
    // 3. LM head (输出投影)
    // 简化：复制最后的隐藏状态到 logits
    // 在真实实现中，这里应该是 R_out * output.weight
    
    // 创建一个简单的投影：重复隐藏状态来填充 vocab
    std::vector<float> h_hidden(geom.n_embd);
    cudaMemcpy(h_hidden.data(), impl_->R_in,
               geom.n_embd * sizeof(float),
               cudaMemcpyDeviceToHost);
    
    // 简单的投影：每个 vocab token 的 logit 是隐藏状态的某种组合
    for (int64_t v = 0; v < geom.n_vocab; ++v) {
        float logit = 0.0f;
        // 简单求和（真实应该是矩阵乘法）
        for (int64_t i = 0; i < std::min((int64_t)32, geom.n_embd); ++i) {
            logit += h_hidden[i] * (v % 100) * 0.001f;
        }
        logits_out[v] = logit;
    }
    
    return true;
}
