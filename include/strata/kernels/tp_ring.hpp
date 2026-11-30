#pragma once
// v100opt TP: the two-card sum of a layer's partial output (sFNX's fp16 + tag exchange over P2P, MIT - see
// src/kernels/cuda/LICENSE.sfnx). Each thread writes one 64-bit word (two fp16 values + the call's tag) into the other
// card's receive buffer, then spins on its own; the sum is card0 + card1 in that order on both cards (bitwise equal).
#include <cstdint>
#include <string>
namespace strata::kernels {
/// Once: peer access both ways, per card a double-set receive buffer (2 x n_calls x max_rows x n/2 words), a window
/// counter and an error word. dev0 / dev1 are the CUDA ordinals of rank 0 and rank 1; n is even.
bool tp_ring_init(int dev0, int dev1, int n, int max_rows, int n_calls, std::string& err);
bool tp_ring_ready();
/// Once per window per card, before its first sum (graph-capturable: it bumps a device counter).
void tp_ring_tick(int rank, void* stream);
/// x[rows][n] (device, fp32) <- the two cards' x summed through fp16; `call` in [0, n_calls), the same order on both cards.
void tp_ring_sum(int rank, float* x, int rows, int call, void* stream);
/// The error word (bit 0x100 = a timeout) of `rank`, read synchronously; clears it when `clear`.
/// Once, after tp_ring_init: the pick exchange buffers (outside any graph capture).
bool tp_ring_pick_init(std::string& err);
/// The greedy token of each row over the two half-vocabularies: logits[rows][n_local] are this card's (global ids
/// vocab_off..); out[t] is the same on both cards, and the one-card argmax's (max, then the lowest id; none -> 0).
/// Error bit 0x200: a timeout. Uses the window counter of tp_ring_tick.
void tp_ring_pick(int rank, const float* logits, int rows, int n_local, int vocab_off, int n_total, int32_t* out,
                  void* stream);
unsigned tp_ring_error(int rank, bool clear);
}
