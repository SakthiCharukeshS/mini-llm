from src.posttrain.chat_format import build_example, collate, PROMPT


class FakeTok:
    eos_token_id = 0

    def encode(self, s):
        return [ord(c) % 50 + 1 for c in s]


def test_prompt_is_masked_response_is_not():
    t = FakeTok()
    ids, labels = build_example(t, "hi", "yo")
    n_prompt = len(t.encode(PROMPT.format(instruction="hi")))
    assert all(l == -100 for l in labels[:n_prompt])
    assert labels[n_prompt:] == ids[n_prompt:]
    assert labels[-1] == t.eos_token_id


def test_collate_pads_and_masks():
    t = FakeTok()
    batch = [build_example(t, "a", "b"), build_example(t, "longer", "answer")]
    ids, labels, mask = collate(batch, pad_id=0)
    assert ids.shape == labels.shape == mask.shape
    assert (labels[mask == 0] == -100).all()
