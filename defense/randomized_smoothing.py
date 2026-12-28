from networkx import selfloop_edges
from numpy.ma import count
from sympy import rad
import torch
from scipy.stats import norm, binom_test
import numpy as np
from math import ceil
from statsmodels.stats.proportion import proportion_confint
from tqdm import tqdm

class Smooth(object):
    ABSTAIN = -1
    def __init__(self, base_classifier: torch.nn.Module, num_classes: int, sigma: float):
        """
        :param base_classifier: maps from [batch x channel x height x width] to [batch x num_classes]
        :param num_classes:
        :param sigma: the noise level hyperparameterattack_result
        """
        self.base_classifier = base_classifier
        self.num_classes = num_classes
        self.sigma = sigma
        
    def _sample_noise(self, x: torch.tensor, num: int = 16, batch_size = 8) -> np.ndarray:
        """ Sample the base classifier's prediction under noisy corruptions of the input x.
        :param x: the input [batch x channel x width x height]
        :param num: number of samples to collect
        :return: an ndarray[int] of length num_classes containing the per-class counts
        """
        self.base_classifier.eval()
        B, C, H, W = x.shape
        
        counts = torch.zeros(
            B,
            self.num_classes,
            device=x.device,
            dtype=torch.int32
        )
        
        with torch.no_grad():
            remaining = num
            pbar = tqdm(total = num, desc = "RS Sampling", leave=False)
            while remaining > 0:
                this_n = min(batch_size, remaining)
                x_rep = x.unsqueeze(1).expand(B, this_n, C, H, W)
                x_rep = x_rep.reshape(B*this_n, C, H,W)
                noise = torch.randn_like(x_rep) * self.sigma
                logits = self.base_classifier(x_rep + noise)
                preds = logits.argmax(1)
                preds = preds.view(B, this_n)
                
                counts.scatter_add_(1, preds, torch.ones_like(preds, dtype=torch.int32))
                remaining -= this_n
                pbar.update(this_n)
            
            pbar.close()
            return counts
                

    def _count_arr(self, arr: np.ndarray, length: int) -> np.ndarray:
        counts = np.zeros(length, dtype=int)
        for idx in arr:
            counts[idx] += 1
        return counts

    def _lower_confidence_bound(self, NA: int, N: int, alpha: float) -> float:
        """ Returns a (1 - alpha) lower confidence bound on a bernoulli proportion.

        This function uses the Clopper-Pearson method.

        :param NA: the number of "successes"
        :param N: the number of total draws
        :param alpha: the confidence level
        :return: a lower bound on the binomial proportion which holds true w.p at least (1 - alpha) over the samples
        """
        return proportion_confint(NA, N, alpha=2 * alpha, method="beta")[0]
    
        
    def certify(self, x: torch.tensor, n0: int, n: int, alpha: float, batch_size: int) -> (int, float):
        """ Monte Carlo algorithm for certifying that g's prediction around x is constant within some L2 radius.
        With probability at least 1 - alpha, the class returned by this method will equal g(x), and g's prediction will
        robust within a L2 ball of radius R around x.

        :param x: the input [channel x height x width]
        :param n0: the number of Monte Carlo samples to use for selection
        :param n: the number of Monte Carlo samples to use for estimation
        :param alpha: the failure probability
        :param batch_size: batch size to use when evaluating the base classifier
        :return: (predicted class, certified radius)
                 in the case of abstention, the class will be ABSTAIN and the radius 0.
        """
        counts_sel = self._sample_noise(x, n0, batch_size)
        counts_est = self._sample_noise(x, n, batch_size)
        
        B = x.shape[0]
        preds = []
        radii = []
        
        for i in range(B):
            cA = counts_sel[i].argmax()
            nA = counts_est[i, cA]
            
            pA = self._lower_confidence_bound(nA, n, alpha)
            if pA < 0.5:
                preds.append(Smooth.ABSTAIN)
                radii.append(0.0)
            else:
                preds.append(cA)
                radii.append(self.sigma * norm.ppf(pA))
        return np.array(preds), np.array(radii)
            
    def predict(self, x: torch.tensor,alpha: float=0.05, n: int = 16, batch_size: int = 8) -> int:
        """ Monte Carlo algorithm for evaluating the prediction of g at x.  With probability at least 1 - alpha, the
        class returned by this method will equal g(x).

        This function uses the hypothesis test described in https://arxiv.org/abs/1610.03944
        for identifying the top category of a multinomial distribution.

        :param x: the input [channel x height x width]
        :param n: the number of Monte Carlo samples to use
        :param alpha: the failure probability
        :param batch_size: batch size to use when evaluating the base classifier
        :return: the predicted class, or ABSTAIN
        """
        counts = self._sample_noise(x, n, batch_size)
        top2_counts, top2_idx = torch.topk(counts, k=2, dim=1)
        
        c1 = top2_counts[:, 0]
        c2 = top2_counts[:, 1]
        
        preds = top2_idx[:, 0]
        return preds
        