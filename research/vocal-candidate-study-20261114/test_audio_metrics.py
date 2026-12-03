import unittest
import numpy as np
from evaluate_audio import acoustic_descriptors
class AudioMetricsTests(unittest.TestCase):
    def test_pitch_tracks_octave_and_not_gain(self):
        sr=22050;t=np.arange(sr)/sr
        low=acoustic_descriptors(.1*np.sin(2*np.pi*220*t),sr)
        quieter=acoustic_descriptors(.02*np.sin(2*np.pi*220*t),sr)
        high=acoustic_descriptors(.1*np.sin(2*np.pi*440*t),sr)
        self.assertAlmostEqual(low['pyin_f0_median_hz'],220,delta=4)
        self.assertAlmostEqual(high['pyin_f0_median_hz']/low['pyin_f0_median_hz'],2,delta=.04)
        self.assertAlmostEqual(quieter['pyin_f0_median_hz'],low['pyin_f0_median_hz'],delta=4)
        self.assertLess(quieter['rms_dbfs'],low['rms_dbfs']-13)
    def test_silence_is_not_voicing(self):
        x=acoustic_descriptors(np.zeros(22050),22050)
        self.assertIsNone(x['pyin_f0_median_hz']);self.assertEqual(x['pyin_voiced_frame_fraction'],0)
    def test_nonfinite_is_rejected(self):
        with self.assertRaises(ValueError):acoustic_descriptors([0,float('nan')],22050)
if __name__=='__main__':unittest.main()
