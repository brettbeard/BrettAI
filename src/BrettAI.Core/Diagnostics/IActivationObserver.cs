namespace BrettAI.Core.Diagnostics;

/// <summary>
/// Optional hook that lets tools look inside the forward pass without cluttering it.
///
/// Transformer.Forward calls Observe(...) at fixed checkpoints (after the embedding, after each layer's
/// attention and feed-forward, at the logits, ...). The names match the hooks added to llama2.c's run.c by
/// tools/llama2c/dump.patch, so the two engines' activations can be compared line by line.
///
/// Checkpoint names: embedding, attn_norm, [q_norm, k_norm: Qwen3 only], q_rope, k_rope, attn_heads, x_after_attn,
/// ffn_out, x_after_ffn, final_norm, logits. Layer is -1 for checkpoints outside the layer loop.
/// </summary>
public interface IActivationObserver
{
    void Observe(string name, int layer, int pos, ReadOnlySpan<float> values);
}
