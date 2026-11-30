"""CPU scoring for the pinned stories260K distilled checkpoint. Requires NumPy."""
import struct

import numpy as np


class Tokenizer:
    """The checkpoint's BPE tokenizer, restricted to the ASCII study vocabulary."""

    def __init__(self, path):
        self.pieces = []
        self.scores = []
        with path.open("rb") as source:
            source.read(4)
            for _ in range(512):
                score, size = struct.unpack("<fi", source.read(8))
                self.pieces.append(source.read(size))
                self.scores.append(score)
        self.ids = {piece: index for index, piece in enumerate(self.pieces)}

    def encode(self, phrase):
        raw = phrase.encode("ascii")
        tokens = [self.ids[b" "]] if raw else []
        tokens.extend(self.ids.get(bytes([char]), char + 3) for char in raw)
        while len(tokens) >= 2:
            best = None
            for pos, (first, second) in enumerate(zip(tokens, tokens[1:])):
                merged = self.ids.get(self.pieces[first] + self.pieces[second])
                if merged is not None and (best is None or self.scores[merged] > best[0]):
                    best = self.scores[merged], pos, merged
            if best is None:
                break
            _, pos, merged = best
            tokens[pos:pos + 2] = [merged]
        return [1, *tokens]


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-5))


def linear(x, weights):
    scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-8) / 127
    rounded = np.clip(np.rint(x / scale), -127, 127) * scale
    return rounded @ weights.T


def logsumexp(x):
    maximum = x.max(axis=-1)
    return maximum + np.log(np.exp(x - maximum[..., None]).sum(axis=-1))


def rotate(x, cos, sin):
    pairs = np.empty_like(x)
    even, odd = x[..., ::2], x[..., 1::2]
    pairs[..., ::2] = even * cos - odd * sin
    pairs[..., 1::2] = even * sin + odd * cos
    return pairs


class StoryReader:
    def __init__(self, weights, tokenizer):
        self.tokenizer = Tokenizer(tokenizer)
        with np.load(weights, allow_pickle=False) as data:
            self.emb = data["emb"]
            self.weights = {key[2:]: data[key] * data["s_" + key[2:]][..., None]
                            for key in data if key.startswith("q_")}

    def logits(self, tokens):
        """Causal forward pass on one sequence. No cross-request cache."""
        length = len(tokens)
        if not 1 <= length <= 256:
            raise ValueError("this reader supports 1 through 256 token positions")
        x = self.emb[tokens]
        angle = np.arange(length, dtype=np.float32)[:, None] * (
            10000.0 ** (-np.arange(0, 8, 2, dtype=np.float32) / 8))
        cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
        future = np.triu(np.ones((length, length), dtype=bool), k=1)
        for layer in range(self.weights["wq"].shape[0]):
            h = rms(x)
            q = rotate(linear(h, self.weights["wq"][layer]).reshape(length, 8, 8), cos, sin)
            k = rotate(linear(h, self.weights["wk"][layer]).reshape(length, 4, 8), cos, sin)
            v = linear(h, self.weights["wv"][layer]).reshape(length, 4, 8)
            k, v = np.repeat(k, 2, axis=1), np.repeat(v, 2, axis=1)
            scores = (q.transpose(1, 0, 2) @ k.transpose(1, 2, 0)) / np.sqrt(np.float32(8))
            scores[:, future] = -np.inf
            attention = np.exp(scores - logsumexp(scores)[..., None])
            value = (attention @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(length, 64)
            x = x + linear(value, self.weights["wo"][layer])
            h = rms(x)
            gate = linear(h, self.weights["w1"][layer])
            product = (gate / (1 + np.exp(-gate))) * linear(h, self.weights["w3"][layer])
            x = x + linear(product, self.weights["w2"][layer])
        return linear(rms(x), self.weights["cls"])

    def score(self, prompt, answers):
        prefix = self.tokenizer.encode(prompt)
        scores = []
        positions = 0
        for answer in answers:
            joined = self.tokenizer.encode(prompt + answer)
            if joined[:len(prefix)] != prefix or len(joined) <= len(prefix):
                raise ValueError("continuation must start at a token boundary")
            inputs, target = joined[:-1], joined[len(prefix):]
            outputs = self.logits(inputs)[len(prefix) - 1:].astype(np.float64)
            logp = outputs[np.arange(len(target)), target] - logsumexp(outputs)
            scores.append(float(logp.sum()))
            positions += len(inputs)
        return scores, positions
