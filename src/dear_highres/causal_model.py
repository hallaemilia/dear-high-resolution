"""DEAR causal-prior layers, derived from xwshen51/DEAR.

Modified for explicit graph validation and abduction-action-prediction
counterfactual interventions. See ``UPSTREAM.md`` for pinned source lineage.
"""

import heapq
import warnings
from numbers import Integral

import torch
from torch import nn
import numpy as np


class InvertiblePriorLinear(nn.Module):
    """docstring for InvertiblePrior"""
    def __init__(self):
        super(InvertiblePriorLinear, self).__init__()
        self.p = nn.Parameter(torch.rand([2]))

    def forward(self, eps):
        o = self.p[0] * eps + self.p[1]
        return o
    def inverse(self, o):
        eps = (o - self.p[1])/self.p[0]
        return eps

class InvertiblePWL(nn.Module):
    """docstring for InvertiblePrior"""
    def __init__(self, vmin = -5, vmax = 5, n=100, use_bias = True):
        super(InvertiblePWL, self).__init__()
        self.p = nn.Parameter(torch.randn([n+1])/5)
        self.int_length = (vmax-vmin)/(n-1)

        self.n = n
        if use_bias:
            self.b = nn.Parameter(torch.randn([1])+vmin)
        else:
            self.b = vmin
        self.points = nn.Parameter(torch.from_numpy(np.linspace(vmin,vmax,n).astype('float32')).view(1,n),
                                   requires_grad = False)
    def to_positive(self,x):
        return torch.exp(x)+1e-3

    def forward(self, eps):
        delta_h = self.int_length * self.to_positive(self.p[1:self.n]).detach()
        delta_bias = torch.zeros([self.n]).to(eps.device)

        delta_bias[0] = self.b
        for i in range(self.n-1):
            delta_bias[i+1] = delta_bias[i] + delta_h[i]
        index = torch.sum(((eps-self.points)>=0).long(),1).detach() # b * 1 from 0 to n

        start_points = index-1
        start_points[start_points<0] = 0
        delta_bias = delta_bias[start_points]
        start_points = torch.squeeze(self.points)[torch.squeeze(start_points)].detach()
        delta_x = eps - start_points.view(-1,1)

        k = self.to_positive(self.p[index])
        delta_fx = delta_x*k.view(-1,1)

        o = delta_fx+delta_bias.view(-1,1)

        return o

    def inverse(self, o):
        delta_h = self.int_length * self.to_positive(self.p[1:self.n]).detach()
        delta_bias = torch.zeros([self.n]).to(o.device)
        delta_bias[0] = self.b
        for i in range(self.n-1):
            delta_bias[i+1] = delta_bias[i] + delta_h[i]
        index = torch.sum(((o-delta_bias)>=0).long(),1).detach() # b * 1 from 0 to n
        start_points = index-1
        start_points[start_points<0] = 0
        delta_bias = delta_bias[start_points]
        intervel_incre = o - delta_bias.view(-1,1)
        start_points = torch.squeeze(self.points)[torch.squeeze(start_points)].detach()
        k = self.to_positive(self.p[index])
        delta_x = intervel_incre/k.view(-1,1)
        eps = delta_x + start_points.view(-1,1)
        return eps

class InvertiblePriorInv(nn.Module):
    """docstring for InvertiblePrior"""
    def __init__(self,prior):
        super(InvertiblePriorInv, self).__init__()
        self.prior = prior
    def forward(self, o):
        return self.prior.inverse(o)
    def inverse(self, eps):
        return self.prior(eps)


class SCM(nn.Module):
    def __init__(self, d, A=None, scm_type='mlp'):
        super().__init__()
        if isinstance(d, bool) or not isinstance(d, Integral) or int(d) <= 0:
            raise ValueError('SCM dimension d must be a positive integer')
        self.d = int(d)
        if A is None:
            self.A_given = None
            self.A_fix_idx = None
        else:
            adjacency = torch.as_tensor(A)
            if tuple(adjacency.shape) != (self.d, self.d):
                raise ValueError(
                    'SCM adjacency must have shape ({0}, {0}), got {1}'.format(
                        self.d, tuple(adjacency.shape)
                    )
                )
            if not torch.isfinite(adjacency).all().item():
                raise ValueError('SCM adjacency must contain only finite values')
            self._topological_order(adjacency.ne(0))
            # These masks constrain optimization and describe graph structure;
            # they are configuration, rather than learned checkpoint state.
            self.A_given = adjacency.detach().clone()
            self.A_fix_idx = adjacency.eq(0).detach().clone()
        self.A = nn.Parameter(torch.zeros(self.d, self.d))

        # Elementwise nonlinear mappings
        if scm_type=='linscm':
            prior_net_model = lambda : InvertiblePriorLinear()
            prior_net_enc_model = lambda x: InvertiblePriorInv(x)
        elif scm_type=='nlrscm':
            prior_net_model = lambda : InvertiblePWL()
            prior_net_enc_model = lambda x: InvertiblePriorInv(x)
        else:
            raise NotImplementedError("Not supported prior network.")

        for i in range(self.d):
            setattr(self, "prior_net%d" % i, prior_net_model())
            setattr(self, "enc_net%d" % i, prior_net_enc_model(getattr(self, "prior_net%d" % i)))

    def set_zero_grad(self):
        if self.A_given is not None and self.A.grad is not None:
            self.A.grad.masked_fill_(self.A_fix_idx.to(self.A.grad.device), 0)

    def prior_nlr(self, z):
        '''Nonlinear transformation f_2(z)'''
        zs = torch.split(z, 1, dim=1)
        z_new = []
        for i in range(self.d):
            z_new.append(getattr(self, "prior_net%d" % i)(zs[i]))
        return torch.cat(z_new, dim=1)

    def enc_nlr(self, z):
        '''f_2^{-1}(z)'''
        zs = torch.split(z, 1, dim=1)
        z_new = []
        for i in range(self.d):
            z_new.append(getattr(self, "enc_net%d" % i)(zs[i]))
        return torch.cat(z_new, dim=1)

    def mask(self, z): # Az
        z = torch.matmul(z, self.A)
        return z

    def inv_cal(self, eps): # (I-A)^{-1}*eps
        adj_normalized = torch.inverse(torch.eye(self.A.shape[0], device=self.A.device) - self.A)
        z_pre = torch.matmul(eps, adj_normalized)
        return z_pre

    def get_eps(self, z):
        '''Returns epsilon from f_2^{-1}(z)'''
        return torch.matmul(z, torch.eye(self.A.shape[0], device=self.A.device) - self.A)

    @staticmethod
    def _topological_order(edge_mask):
        """Return a stable parent-before-child order or reject a cyclic graph.

        DEAR stores adjacency in row-source/column-child orientation:
        ``A[parent, child]``.  A diagonal entry is therefore a self-cycle.
        """
        edge_mask = torch.as_tensor(edge_mask, dtype=torch.bool, device='cpu')
        if edge_mask.ndim != 2 or edge_mask.shape[0] != edge_mask.shape[1]:
            raise ValueError('SCM graph mask must be a square matrix')
        if torch.diagonal(edge_mask).any().item():
            raise ValueError('SCM adjacency must be a DAG; self-loops are not allowed')

        d = edge_mask.shape[0]
        indegree = edge_mask.sum(dim=0).tolist()
        ready = [node for node, degree in enumerate(indegree) if degree == 0]
        heapq.heapify(ready)
        order = []
        while ready:
            parent = heapq.heappop(ready)
            order.append(parent)
            for child in torch.nonzero(edge_mask[parent], as_tuple=False).flatten().tolist():
                indegree[child] -= 1
                if indegree[child] == 0:
                    heapq.heappush(ready, child)
        if len(order) != d:
            raise ValueError('SCM adjacency must be a DAG; a directed cycle was found')
        return order

    def _graph_edge_mask(self):
        # Include configured-but-currently-zero edges so their ordering remains
        # well defined while A is learned from its all-zero initialization.
        edge_mask = self.A.detach().cpu().ne(0)
        if self.A_given is not None:
            edge_mask.logical_or_(self.A_given.detach().cpu().ne(0))
        return edge_mask

    def _validate_factual(self, z_factual):
        if not torch.is_tensor(z_factual):
            raise TypeError('z_factual must be a torch.Tensor')
        if z_factual.ndim != 2 or z_factual.shape[1] != self.d:
            raise ValueError(
                'z_factual must have shape [batch, {}], got {}'.format(
                    self.d, tuple(z_factual.shape)
                )
            )
        if z_factual.shape[0] == 0:
            raise ValueError('z_factual batch must not be empty')
        if not z_factual.is_floating_point():
            raise TypeError('z_factual must have a floating-point dtype')
        if z_factual.device != self.A.device:
            raise ValueError(
                'z_factual and SCM must be on the same device, got {} and {}'.format(
                    z_factual.device, self.A.device
                )
            )
        if not torch.isfinite(z_factual).all().item():
            raise ValueError('z_factual must contain only finite values')

    def _normalize_interventions(self, z_factual, intervention_indices, intervention_values):
        if torch.is_tensor(intervention_indices):
            if intervention_indices.ndim != 1:
                raise ValueError('intervention_indices must be a one-dimensional ordered sequence')
            raw_indices = intervention_indices.detach().cpu().tolist()
        else:
            try:
                raw_indices = list(intervention_indices)
            except TypeError as exc:
                raise TypeError('intervention_indices must be an ordered sequence') from exc

        indices = []
        for index in raw_indices:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError('every intervention index must be an integer')
            index = int(index)
            if not 0 <= index < self.d:
                raise IndexError(
                    'intervention index {} is outside [0, {})'.format(index, self.d)
                )
            indices.append(index)
        if len(set(indices)) != len(indices):
            raise ValueError('intervention_indices must not contain duplicates')

        batch_size = z_factual.shape[0]
        n_interventions = len(indices)
        if n_interventions == 0:
            if intervention_values is not None:
                empty_values = torch.as_tensor(intervention_values)
                if empty_values.numel() != 0:
                    raise ValueError('intervention_values must be empty when no indices are supplied')
            return indices, z_factual.new_empty((batch_size, 0))
        if intervention_values is None:
            raise ValueError('intervention_values are required when intervention_indices is non-empty')

        values = torch.as_tensor(
            intervention_values, dtype=z_factual.dtype, device=z_factual.device
        )
        if values.ndim == 0:
            if n_interventions != 1:
                raise ValueError('a scalar intervention value is valid for exactly one index')
            values = values.reshape(1, 1).expand(batch_size, 1)
        elif values.ndim == 1:
            if values.shape[0] == n_interventions:
                values = values.reshape(1, n_interventions).expand(batch_size, n_interventions)
            elif n_interventions == 1 and values.shape[0] == batch_size:
                values = values.reshape(batch_size, 1)
            else:
                raise ValueError(
                    'one-dimensional intervention_values must have length {} '
                    '(or batch size {} for one target), got {}'.format(
                        n_interventions, batch_size, values.shape[0]
                    )
                )
        elif values.ndim == 2:
            if tuple(values.shape) == (1, n_interventions):
                values = values.expand(batch_size, n_interventions)
            elif tuple(values.shape) != (batch_size, n_interventions):
                raise ValueError(
                    'intervention_values must have shape [{}, {}], got {}'.format(
                        batch_size, n_interventions, tuple(values.shape)
                    )
                )
        else:
            raise ValueError('intervention_values must be scalar, [targets], or [batch, targets]')
        if not torch.isfinite(values).all().item():
            raise ValueError('intervention_values must contain only finite values')
        return indices, values

    def counterfactual(self, z_factual, intervention_indices, intervention_values=None):
        """Compute an explicit abduction-action-prediction counterfactual.

        ``z_factual`` and ``intervention_values`` are in the nonlinear causal
        latent domain returned by this SCM.  Indices and value columns are
        ordered pairs.  Values may be ``[targets]`` (broadcast over the batch)
        or ``[batch, targets]``.  Graph orientation is
        ``A[parent, child]``.  Intervened coordinates are clamped exactly;
        non-intervened coordinates are recomputed in topological order using
        the factual sample's abducted exogenous noise.
        """
        self._validate_factual(z_factual)
        edge_mask = self._graph_edge_mask()
        order = self._topological_order(edge_mask)
        indices, values = self._normalize_interventions(
            z_factual, intervention_indices, intervention_values
        )
        if not indices or torch.equal(values, z_factual[:, indices]):
            # Besides avoiding unnecessary numerical inversion, this makes a
            # no-op (including do(current value)) bit-exact and guarantees
            # distinct output storage.
            return z_factual.clone()

        z_linear_factual = self.enc_nlr(z_factual)
        eps_factual = self.get_eps(z_linear_factual)
        intervention_linear = {
            node: getattr(self, 'enc_net%d' % node)(values[:, position:position + 1])
            for position, node in enumerate(indices)
        }

        columns = [None] * self.d
        for node in order:
            if node in intervention_linear:
                columns[node] = intervention_linear[node]
                continue
            node_value = eps_factual[:, node:node + 1]
            parents = torch.nonzero(edge_mask[:, node], as_tuple=False).flatten().tolist()
            for parent in parents:
                node_value = node_value + columns[parent] * self.A[parent, node]
            columns[node] = node_value
        z_counterfactual = self.prior_nlr(torch.cat(columns, dim=1))
        # Preserve action values bit-exactly at the API boundary.  This also
        # avoids tiny inverse/forward round-off from making a do-value appear
        # to drift while descendants still use its correctly inverted value.
        value_position = {node: position for position, node in enumerate(indices)}
        return torch.cat([
            values[:, value_position[node]:value_position[node] + 1]
            if node in value_position else z_counterfactual[:, node:node + 1]
            for node in range(self.d)
        ], dim=1)

    def do_intervention(self, z_factual, intervention_indices, intervention_values=None):
        """Alias for :meth:`counterfactual` using explicit do-operator naming."""
        return self.counterfactual(z_factual, intervention_indices, intervention_values)

    def intervene(self, z, z_ori):
        """Deprecated compatibility wrapper around :meth:`counterfactual`.

        Coordinates that differ between candidate ``z`` and factual ``z_ori``
        are treated as simultaneous intervention targets.  New code should
        pass target indices and values explicitly to ``counterfactual``.
        """
        warnings.warn(
            'SCM.intervene(candidate, factual) is deprecated; use '
            'SCM.counterfactual(factual, indices, values)',
            DeprecationWarning,
            stacklevel=2,
        )
        self._validate_factual(z_ori)
        if not torch.is_tensor(z) or tuple(z.shape) != tuple(z_ori.shape):
            raise ValueError('candidate z must be a tensor with the same shape as z_ori')
        changed = torch.any(z.detach() != z_ori.detach(), dim=0)
        indices = torch.nonzero(changed, as_tuple=False).flatten().tolist()
        values = z[:, indices] if indices else None
        return self.counterfactual(z_ori, indices, values)

    def forward(self, eps=None, z=None):
        if eps is not None and z is None:
            # (I-A.t)^{-1}*eps
            z = self.inv_cal(eps) # n x d
            # nonlinear transform
            return self.prior_nlr(z)
        else:
            # f_2^{-1}(z)
            z = self.enc_nlr(z)
            # mask z
            z_new = self.mask(z) # new f_2^{-1}(z) (without noise)
            return z_new, z
