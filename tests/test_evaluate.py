"""Image-domain boundary conversion for saved images."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dear_highres.evaluate import _save_grid, interleave_recon_grid
from dear_highres.image_domain import denorm


class DenormTest(unittest.TestCase):
    def test_denorm_is_the_fixed_affine_inverse_of_training_normalization(self):
        x = torch.tensor([-1.0, 0.0, 1.0])
        torch.testing.assert_close(denorm(x), torch.tensor([0.0, 0.5, 1.0]))

    def test_denorm_clamps_out_of_range_values(self):
        x = torch.tensor([-1.5, 1.5])
        result = denorm(x)
        self.assertTrue(torch.all(result >= 0.0))
        self.assertTrue(torch.all(result <= 1.0))

    def test_saved_image_uses_fixed_mapping_not_per_image_min_max(self):
        """A per-image min/max rescale would stretch this low-contrast batch to full range;
        the fixed (x+1)/2 mapping must not."""
        # A batch whose true range is [-0.5, 0.5] in model space -> [0.25, 0.75] in [0,1].
        batch = torch.full((1, 3, 2, 2), 0.0)
        batch[0, :, 0, 0] = -0.5
        batch[0, :, 1, 1] = 0.5
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'grid.png'
            _save_grid(denorm(batch), path, nrow=1)
            saved = np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255.0
        # Corners must reflect the fixed [-1,1]->[0,1] mapping (0.25 / 0.75), not
        # min/max-stretched values of 0.0 / 1.0.
        self.assertAlmostEqual(float(saved[0, 0, 0]), 0.25, delta=0.02)
        self.assertAlmostEqual(float(saved[1, 1, 0]), 0.75, delta=0.02)


class InterleaveReconGridTest(unittest.TestCase):
    def test_alternates_real_and_reconstructed(self):
        x = torch.zeros(2, 3, 4, 4)
        x_recon = torch.ones(2, 3, 4, 4)
        grid = interleave_recon_grid(x, x_recon)
        self.assertEqual(grid.shape[0], 4)
        torch.testing.assert_close(grid[0], x[0])
        torch.testing.assert_close(grid[1], x_recon[0])
        torch.testing.assert_close(grid[2], x[1])
        torch.testing.assert_close(grid[3], x_recon[1])


if __name__ == '__main__':
    unittest.main()
