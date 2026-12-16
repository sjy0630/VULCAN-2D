import unittest
import numpy as np
from analysis.observed_reset_history import ObservedResetHistory


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.v=np.array([0.,-.15,-.6,-.2,0.])
        self.h=ObservedResetHistory(self.v,window=2)
        self.a=abs(self.v)*1e-6

    def test_cut_chain(self):
        self.h.update(1,self.v,self.a)
        with self.assertRaises(ValueError):self.h.predict(3)
        self.h.update(3,self.v,self.a*2)
        self.assertEqual(self.h.predict(4)['n_history'],1)
        with self.assertRaises(ValueError):self.h.update(3,self.v,self.a)

    def test_window_and_entry(self):
        for k in range(1,4):self.h.update(k,self.v,self.a*k)
        z=self.h.predict(4,entry_a=self.a[1]*3)
        self.assertEqual(z['start_index'],2)
        self.assertEqual(z['n_history'],2)
        np.testing.assert_allclose(z['quantiles_a'][1,0],self.a[2]*3)

    def test_defensive_copy(self):
        self.h.update(1,self.v,self.a)
        self.a[:]=0
        self.assertGreater(self.h.predict(2)['quantiles_a'][1,2],0)
        with self.assertRaises(ValueError):self.h.update(2,-self.v,self.a)
