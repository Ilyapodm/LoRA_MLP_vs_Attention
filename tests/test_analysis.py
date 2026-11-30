"""Known-answer checks for norms, exact paired tests, Holm and stratified resampling."""
import math
import unittest

import numpy as np
import torch

from study_norms import matrix_norms, aggregate_norms, validate_adapter_recipe
from study_statistics import exact_mcnemar, holm_adjust, stratified_bootstrap, classification_metrics


class AnalysisTests(unittest.TestCase):
    def test_peft_minimized_target_names_preserve_exact_selected_modules(self):
        from study_configs import CONFIGS, MODEL_ID, lora_config, targets
        revision='a'*40
        for name, suffixes in [('A-iso',['query','key','value','attention.output.dense']),
                               ('M-iso',['intermediate.dense']+[f'{i}.output.dense' for i in range(12)]),
                               ('B-iso',['query','key','value','dense'])]:
            recipe=lora_config(CONFIGS[name]).to_dict()
            recipe.update(base_model_name_or_path=MODEL_ID,revision=revision,target_modules=suffixes)
            self.assertEqual(validate_adapter_recipe(recipe,name,revision),targets(CONFIGS[name]))
            recipe['target_modules']=['query']
            with self.assertRaises(ValueError): validate_adapter_recipe(recipe,name,revision)

    def test_scaled_ba_and_zero_initial_update(self):
        base = torch.diag(torch.tensor([3.,4.]))
        a, b = torch.tensor([[1.,2.]]), torch.tensor([[3.],[4.]])
        row = matrix_norms(base,a,b,2)
        self.assertEqual(row['base_sq_frobenius'],25)
        self.assertEqual(row['delta_sq_frobenius'],500)
        self.assertAlmostEqual(row['relative_frobenius'],math.sqrt(20))
        self.assertEqual(matrix_norms(base,a,torch.zeros_like(b),1)['relative_frobenius'],0)

    def test_group_norm_uses_ratio_of_sums(self):
        value = aggregate_norms([{'base_sq_frobenius':1,'delta_sq_frobenius':1},
                                 {'base_sq_frobenius':99,'delta_sq_frobenius':0}])
        self.assertEqual(value['relative_frobenius'],.1)
        self.assertNotEqual(value['relative_frobenius'],.5)

    def test_norm_rejects_undefined_nonfinite_and_wrong_dtype(self):
        good = torch.ones(2,2)
        for base, a, b, scale in [(torch.zeros(2,2),good,good,1),
            (good.double(),good,good,1),(good,good*float('nan'),good,1),
            (good,torch.ones(1,3),torch.ones(2,1),1),(good,good,good,float('inf'))]:
            with self.assertRaises(ValueError): matrix_norms(base,a,b,scale)

    def test_mcnemar_exact_known_tail_and_orientation(self):
        left = np.array([True]*10+[False]*3)
        right = np.array([False]*10+[False,True,True])
        row = exact_mcnemar(left,right)
        self.assertEqual((row['left_only_correct'],row['right_only_correct'],row['both_wrong']), (10,2,1))
        self.assertEqual(row['p_exact'],2*sum(math.comb(12,k) for k in range(3))/4096)
        self.assertEqual(exact_mcnemar(right,left)['p_exact'],row['p_exact'])
        self.assertEqual(exact_mcnemar(left,left)['p_exact'],1)
        self.assertEqual(exact_mcnemar(np.ones(10,dtype=bool),np.zeros(10,dtype=bool))['p_exact'],2/1024)

    def test_mcnemar_exhaustive_small_discordance_counts(self):
        for n in range(1,15):
            for b in range(n+1):
                left=np.arange(n)<b
                right=~left
                tail=sum(math.comb(n,k) for k in range(min(b,n-b)+1))
                self.assertEqual(exact_mcnemar(left,right)['p_exact'],min(1,2*tail/2**n))

    def test_holm_known_family_ties_and_reordering(self):
        np.testing.assert_allclose(holm_adjust([.01,.04,.03,.2]),[.04,.09,.09,.2])
        np.testing.assert_allclose(holm_adjust([.01,.01,1]),[.03,.03,1])
        np.testing.assert_allclose(holm_adjust([.2,.03,.04,.01]),[.2,.09,.09,.04])
        for invalid in ([float('nan')],[1.01],[-.01],[]):
            with self.assertRaises(ValueError): holm_adjust(invalid)

    def test_bootstrap_strata_shared_indices_and_seed_averaging(self):
        labels=np.array([10,10,20,20,20])
        d=np.array([[1.,1.,-1.,-1.,-1.],[-1.,-1.,1.,1.,1.]])
        draws=stratified_bootstrap(d,labels,101,2026,batch_size=7)
        np.testing.assert_allclose(draws,np.tile([-20.,20.],(101,1)))
        labels=np.array([0,0,1,1])
        d=np.array([[0.,1.,2.,3.],[0.,-1.,-2.,-3.]])
        draws=stratified_bootstrap(d,labels,100,2026,batch_size=7)
        np.testing.assert_array_equal(draws[:,0],-draws[:,1])
        np.testing.assert_array_equal(draws,stratified_bootstrap(d,labels,100,2026,batch_size=32))
        # Per-image seed differences cancel before resampling; seed is not an image replicate.
        averaged=np.mean(np.array([[1.,-1.,1.,-1.],[-1.,1.,-1.,1.],[0.,0.,0.,0.]]),axis=0)[None,:]
        np.testing.assert_array_equal(stratified_bootstrap(averaged,labels,100,2026),np.zeros((100,1)))

    def test_classification_known_confusion_zero_predictions_and_absent_class(self):
        metrics, confusion=classification_metrics(np.array([0,0,1,1]),np.array([0,1,1,1]),3)
        np.testing.assert_array_equal(confusion,[[1,1,0],[0,2,0],[0,0,0]])
        self.assertEqual(metrics['accuracy'],.75)
        self.assertAlmostEqual(metrics['macro_precision'],(1+2/3)/3)
        self.assertAlmostEqual(metrics['macro_recall'],.5)
        self.assertAlmostEqual(metrics['macro_f1'],(2/3+.8)/3)
        self.assertEqual(metrics['per_class'][2]['f1'],0)


if __name__ == '__main__': unittest.main()
