#!/usr/bin/env python3
"""
MDC_Dirac_Fluid_MDC_native.py

MDC-native Dirac fluid toy:
 - Uses an internal Tesseract tensor T_{AB} (Frobenius-normalized)
 - Builds a projector Pi^mu_A to map internal modes A -> spacetime mu
 - Dirac spinors at discrete 'sites' (flavor x color)
 - Mass is endogenous: m = m0 * (1 + kappa * Tr(T^2))
 - Cost includes Dirac-like residual, normalization (information conservation),
   and soft coupling to T (to prefer solutions consistent with internal reflection).
 - Emergent fields computed via projection: emergent metric, EM tensor, entropy.
Author: Father’ MDC style (toy experiment) - Đồng Xuân Thuỷ
"""
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# ------------------------
# Utilities
# ------------------------
def orthonormalize_columns(mat):
    """Gram-Schmidt columns -> orthonormal columns (nxm -> n x m)"""
    Q = np.array(mat, dtype=np.float64, copy=True)
    n, m = Q.shape
    for i in range(m):
        v = Q[:, i]
        for j in range(i):
            q = Q[:, j]
            v = v - np.dot(q, v) * q
        norm = np.linalg.norm(v)
        if norm < 1e-12:
            # replace with random orth component
            v = np.random.randn(n)
            for j in range(i):
                q = Q[:, j]
                v = v - np.dot(q, v) * q
            norm = np.linalg.norm(v) + 1e-12
        Q[:, i] = v / norm
    return Q

# ------------------------
# MD Cores
# ------------------------
class MDCTesseract:
    """
    Simple Tesseract model: T_{AB} Hermitian (we use real symmetric for toy),
    normalized by Frobenius norm = 1, optional determinant-soft constraint.
    """
    def __init__(self, N_internal=8, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.N = N_internal
        # symmetric real matrix as toy for Hermitian
        X = np.random.randn(self.N, self.N)
        T = 0.5 * (X + X.T)
        self.T = T
        # normalize Frobenius
        self.normalize()
    
    def normalize(self):
        fn = np.linalg.norm(self.T, 'fro')
        if fn < 1e-16:
            fn = 1.0
        self.T /= fn
    
    def trace_sq(self):
        return np.trace(self.T @ self.T)
    
    def det(self):
        return np.linalg.det(self.T)
    
    def get_T(self):
        return self.T.copy()

class MDCDiracFluidMDC:
    def __init__(self, N_flavors=2, N_colors=3, N_internal=8, m0=0.5, kappa=0.2, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.N_spinor = 4
        self.N_flavors = N_flavors
        self.N_colors = N_colors
        self.N_sites = N_flavors * N_colors
        self.dof = self.N_spinor * self.N_sites
        
        # initialize psi as (4, N_sites) complex
        psi = np.random.randn(self.N_spinor, self.N_sites) + 1j * np.random.randn(self.N_spinor, self.N_sites)
        psi /= np.linalg.norm(psi)
        self.psi = psi
        
        # gamma matrices (Dirac representation) (4x4 real/complex)
        self.gamma_mu = self._setup_gamma_matrices()
        
        # internal Tesseract and projector Pi^mu_A (4 x N_internal)
        self.tesseract = MDCTesseract(N_internal=N_internal, seed=seed)
        # build random projector then orthonormalize columns (we want Pi_mu^A with mu rows)
        raw = np.random.randn(4, N_internal)
        self.Pi = orthonormalize_columns(raw)  # 4 x N_internal, columns orthonormal (Pi^T Pi = I)
        # make sure Pi respects Pi^mu_A Pi_mu^B = delta^{A B} approximately if columns orthonormal in R^4
        # Note: if N_internal > 4 columns can't be orthonormal; GS will produce 4 orthonormal then others random small.
        
        # emergent properties
        self.emergent_properties = {}
        self.history = []
        
        # mass params
        self.m0 = float(m0)
        self.kappa = float(kappa)
        
        # penalty weights
        self.w_dirac = 1.0
        self.w_norm = 1e3
        self.w_Tcoup = 10.0  # encourage consistency with T
        
    def _setup_gamma_matrices(self):
        gamma0 = np.array([[1,0,0,0],[0,1,0,0],[0,0,-1,0],[0,0,0,-1]], dtype=complex)
        gamma1 = np.array([[0,0,0,1],[0,0,1,0],[0,-1,0,0],[-1,0,0,0]], dtype=complex)
        gamma2 = np.array([[0,0,0,-1j],[0,0,1j,0],[0,1j,0,0],[-1j,0,0,0]], dtype=complex)
        gamma3 = np.array([[0,0,1,0],[0,0,0,-1],[-1,0,0,0],[0,1,0,0]], dtype=complex)
        return [gamma0, gamma1, gamma2, gamma3]
    
    # -------------------------
    # MDC-specific constructs
    # -------------------------
    def mass_from_T(self):
        # m = m0 * (1 + kappa * Tr(T^2)) — simple endogenous mass
        trsq = self.tesseract.trace_sq()
        return self.m0 * (1.0 + self.kappa * trsq)
    
    def projected_metric(self):
        # g_{mu nu} = eta_{mu nu} + beta * Pi_mu^A Pi_nu^B T_{AB}
        beta = 0.1
        T = self.tesseract.get_T()
        # Pi is 4 x Nint, T is Nint x Nint -> M = Pi * T * Pi^T (4x4)
        M = self.Pi @ (T @ self.Pi.T)
        eta = np.diag([-1.0, 1.0, 1.0, 1.0])
        g = eta + beta * M
        return g
    
    def psi_to_density_matrix(self):
        # shape (4, N_sites) -> rho = psi psi^\dagger (4x4) traced over sites
        # build site-summed reduced density for spinor space: rho = sum_s psi_s psi_s^dag / trace
        rho = np.zeros((self.N_spinor, self.N_spinor), dtype=complex)
        for s in range(self.N_sites):
            v = self.psi[:, s:s+1]  # (4,1)
            rho += v @ v.conj().T
        tr = np.trace(rho)
        if np.abs(tr) < 1e-20:
            tr = 1.0
        return rho / tr
    
    def compute_dirac_current(self):
        # j^mu = sum_s psi_bar gamma^mu psi (real)
        j = np.zeros(4, dtype=float)
        for s in range(self.N_sites):
            psi_s = self.psi[:, s:s+1]  # (4,1)
            psi_bar = (psi_s.conj().T @ self.gamma_mu[0])  # (1,4)
            for mu in range(4):
                val = psi_bar @ (self.gamma_mu[mu] @ psi_s)  # (1,1) scalar complex
                j[mu] += np.real(val[0,0])
        return j
    
    def compute_stress_energy(self):
        j = self.compute_dirac_current()
        T = np.outer(j, j)
        # add pressure-like term from internal amplitude
        pressure = np.linalg.norm(self.psi)**2 / max(1, self.N_sites)
        for i in range(1,4):
            T[i,i] += pressure
        return T
    
    def compute_entropy(self):
        rho = self.psi_to_density_matrix()
        eig = np.real(np.linalg.eigvals(rho))
        eig = np.clip(eig, 1e-15, None)
        return -np.sum(eig * np.log(eig))
    
    # -------------------------
    # Cost + evolve
    # -------------------------
    def _dirac_residual_norm(self, psi_array):
        # psi_array is complex (4,N_sites)
        # compute discrete derivatives along site index (toy spatial chain)
        dpsi = np.roll(psi_array, -1, axis=1) - np.roll(psi_array, 1, axis=1)
        m = self.mass_from_T()
        res_norm = 0.0
        # i gamma^mu partial_mu psi - m psi
        # For toy: interpret mu index as direction mixing using gamma matrices and dpsi as derivative along internal chain
        # We'll build an effective operator: sum_mu i gamma_mu * (dpsi scaled) - m * psi
        for s in range(self.N_sites):
            local = np.zeros((self.N_spinor, 1), dtype=complex)
            for mu in range(4):
                # use dpsi[:,s] as proxy for partial_mu in toy sense, distribute equally
                partial = dpsi[:, s:s+1]
                term = 1j * (self.gamma_mu[mu] @ partial) * (1.0 / 4.0)
                local += term
            local -= m * psi_array[:, s:s+1]
            res_norm += np.linalg.norm(local)**2
        return np.real(res_norm)
    
    def _T_coupling_penalty(self, psi_array):
        # Encourage psi to align with some projector derived from T and Pi
        # Build effective "preferred spinor" from T -> collapse to 4-vector via Pi * (T contraction)
        # This is toy: compute v_mu = Pi @ (diag(T) clipped) then map to a 4-component complex vector target per site
        T = self.tesseract.get_T()
        # use diagonal of T (length Nint), project to mu
        diagT = np.diag(T)
        v4 = self.Pi @ diagT  # 4-vector
        # form target spinor = (v0+ i v1, v2 + i v3, v0 - i v1, v2 - i v3) normalized
        t0 = v4[0] + 1j * v4[1]
        t1 = v4[2] + 1j * v4[3] if v4.size >= 4 else v4[0] + 1j*v4[1]
        target = np.array([t0, t1, np.conj(t0), np.conj(t1)], dtype=complex)
        if np.linalg.norm(target) < 1e-12:
            return 0.0
        target = target / np.linalg.norm(target)
        penalty = 0.0
        for s in range(self.N_sites):
            diff = psi_array[:, s] / (np.linalg.norm(psi_array[:, s]) + 1e-12) - target
            penalty += np.linalg.norm(diff)**2
        return penalty
    
    def dirac_fluid_cost_flat(self, x_flat):
        # x_flat is real vector with real parts then imag parts OR interleaved; we will use interleaved: [Re..., Im...]
        N = self.N_spinor * self.N_sites
        re = x_flat[:N].reshape(self.N_spinor, self.N_sites)
        im = x_flat[N:].reshape(self.N_spinor, self.N_sites)
        psi_c = re + 1j * im
        
        dirac_pen = self.w_dirac * self._dirac_residual_norm(psi_c)
        norm_pen = self.w_norm * (np.linalg.norm(psi_c) - 1.0)**2
        Tpen = self.w_Tcoup * self._T_coupling_penalty(psi_c)
        total = dirac_pen + norm_pen + Tpen
        return float(np.real(total))
    
    def evolve_dirac_fluid(self, maxiter=80):
        # pack psi into real vector
        re = np.real(self.psi).reshape(-1)
        im = np.imag(self.psi).reshape(-1)
        x0 = np.concatenate([re, im])
        bounds = None  # leave unconstrained (norm penalty strong)
        res = minimize(self.dirac_fluid_cost_flat, x0, method='L-BFGS-B',
                       options={'maxiter': maxiter, 'gtol':1e-6})
        if res.success:
            N = self.N_spinor * self.N_sites
            re_n = res.x[:N].reshape(self.N_spinor, self.N_sites)
            im_n = res.x[N:].reshape(self.N_spinor, self.N_sites)
            self.psi = re_n + 1j * im_n
            # renormalize total
            self.psi /= np.linalg.norm(self.psi) + 1e-12
        else:
            # fallback: small step gradient-less renormalize
            self.psi /= np.linalg.norm(self.psi) + 1e-12
        
        # update emergent properties and history
        self.calculate_emergent_fields()
        self.history.append(self.psi.copy())
        return self.psi
    
    # -------------------------
    # Emergent fields & diagnostics
    # -------------------------
    def calculate_emergent_fields(self):
        j = self.compute_dirac_current()
        F_em = np.outer(j, j)
        T_emerg = self.compute_stress_energy()
        g = self.projected_metric()
        alpha_EM = np.linalg.norm(F_em)
        G_grav = np.linalg.norm(T_emerg)
        entropy = self.compute_entropy()
        metric_det = np.linalg.det(g)
        self.emergent_properties = {
            'alpha_EM': float(alpha_EM),
            'G_gravity': float(G_grav),
            'entropy': float(entropy),
            'current_norm': float(np.linalg.norm(j)),
            'metric_det': float(metric_det),
            'mass': float(self.mass_from_T()),
            'trace_T2': float(self.tesseract.trace_sq())
        }
        return self.emergent_properties

# ------------------------
# Runner / Visualization
# ------------------------
def run_mdc_simulation(steps=40, seed=42):
    fluid = MDCDiracFluidMDC(N_flavors=2, N_colors=3, N_internal=8, m0=0.3, kappa=0.6, seed=seed)
    history_alpha = []
    history_G = []
    history_S = []
    history_mass = []
    
    print("🚀 MDC-Native Dirac Fluid (toy) — running")
    for i in range(steps):
        fluid.evolve_dirac_fluid(maxiter=40)
        props = fluid.emergent_properties
        history_alpha.append(props['alpha_EM'])
        history_G.append(props['G_gravity'])
        history_S.append(props['entropy'])
        history_mass.append(props['mass'])
        if i % 5 == 0:
            print(f"Step {i}: α_EM={props['alpha_EM']:.5g}, G={props['G_gravity']:.5g}, S={props['entropy']:.5g}, m={props['mass']:.5g}")
    
    # Plot
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1)
    plt.plot(history_alpha)
    plt.title('Emergent α_EM')
    plt.ylabel('α_EM')
    plt.subplot(1,3,2)
    plt.plot(history_G)
    plt.title('Emergent G_gravity')
    plt.ylabel('G (arb)')
    plt.subplot(1,3,3)
    plt.plot(history_S)
    plt.title('Entanglement Entropy S')
    plt.ylabel('S')
    plt.tight_layout()
    plt.show()
    
    return fluid

if __name__ == "__main__":
    f = run_mdc_simulation(steps=30, seed=123)
    print("Final emergent props:", f.emergent_properties)
