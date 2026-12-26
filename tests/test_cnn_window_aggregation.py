"""Check recording-level evaluation with unequal window counts."""
import unittest

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from train_cnn import collate_recordings, run_epoch


class WindowAggregationTests(unittest.TestCase):
    def test_each_recording_gets_one_prediction(self):
        # Three windows for one recording; one for the other. Averaging logits
        # or flattening the window labels would produce a different protocol.
        first = torch.tensor([[4., 0., 0., 0.], [0., 2., 0., 0.], [0., 2., 0., 0.]])
        second = torch.tensor([[0., 0., 3., 0.]])
        batch = [(first, 1, 0), (second, 2, 1)]
        loader = DataLoader(batch, batch_size=2, collate_fn=collate_recordings)
        result = run_epoch(torch.nn.Identity(), loader, torch.nn.CrossEntropyLoss(),
                           torch.device('cpu'), {'accuracy_score': accuracy_score, 'f1_score': f1_score})
        expected = torch.stack([first.softmax(1).mean(0), second.softmax(1).mean(0)]).numpy()
        np.testing.assert_allclose(result['probabilities'], expected, atol=1e-6)
        self.assertEqual(result['indices'].tolist(), [0, 1])
        self.assertEqual(result['predictions'].tolist(), [1, 2])
        self.assertEqual(result['accuracy'], 1.)


if __name__ == '__main__':
    unittest.main()
