"""Resume E7 evaluation while preserving its original manifest and script hash."""
import json

import evaluate_e7 as evaluation


original_load = evaluation.e.load
formal_root = (evaluation.OUT / 'formal').resolve()


def load_manifest_compat(path):
    data = original_load(path)
    path = evaluation.Path(path).resolve()
    if path.name == 'manifest.json' and path.parent.parent == formal_root:
        # JSON stores tuples as lists; compare the same data in its original form.
        if 'tables' in data:
            data['tables'] = {key: tuple(value) for key, value in data['tables'].items()}
    return data


if __name__ == '__main__':
    evaluation.e.load = load_manifest_compat
    evaluation.torch.set_num_threads(1)
    evaluation.run(False)
