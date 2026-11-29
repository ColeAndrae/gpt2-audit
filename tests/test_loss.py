import torch
from audit.model import forward, loss


def test_loss(gpt2, tokenizer):

    ids = torch.load('data/wikitext2_chunks.pt')[:1]

    expected = gpt2(ids, labels=ids).loss
    actual = loss(forward(ids), ids)

    assert torch.allclose(actual, expected, atol=1e-4)

