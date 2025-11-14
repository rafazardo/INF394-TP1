import numpy as np
from .morph_core import indices_delaunay  # os alunos podem reutilizar

# ------------------------- Funções a implementar pelos estudantes -------------------------

def pontos_medios(pA, pB):
    """
    Retorna os pontos médios (N,2) entre pA e pB.
    """
    return (pA + pB) / 2

def indices_pontos_medios(pA, pB):
    """
    Calcula a triangulação de Delaunay nos pontos médios e retorna (M,3) int.
    Dica: use pontos_medios + indices_delaunay().
    """
    pm = pontos_medios(pA, pB)
    triangulos = indices_delaunay(pm)
    return triangulos

# Interpoladoras
def linear(t, a=1.0, b=0.0):
    """
    Interpolação linear: a*t + b (espera-se mapear t em [0,1]).
    """
    resultado = a * t + b
    return resultado

def sigmoide(t, k):
    """
    Sigmoide centrada em 0.5, normalizada para [0,1].
    k controla a "inclinação": maior k => transição mais rápida no meio.
    """
    sig_t = 1.0 / (1.0 + np.exp(-k * (t - 0.5)))
    sig_0 = 1.0 / (1.0 + np.exp(-k * (0.0 - 0.5)))
    sig_1 = 1.0 / (1.0 + np.exp(-k * (1.0 - 0.5)))
    resultado = (sig_t - sig_0) / (sig_1 - sig_0)
    return resultado

def dummy(t):
    """
    Função 'dummy' que pode ser usada como exemplo de função constante.
    """
    return 0.5

# Geometria / warping por triângulos
def _det3(a, b, c):
    """
    Determinante 2D para área assinada (auxiliar das baricêntricas).
    """
    det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return det

def _transf_baricentrica(pt, tri):
    """
    pt: (x,y)
    tri: (3,2) com vértices v1,v2,v3
    Retorna (w1,w2,w3); espera-se w1+w2+w3=1 quando pt está no plano do tri.
    """
    v1 = tri[0]
    v2 = tri[1]
    v3 = tri[2]
    
    area_total = _det3(v1, v2, v3)
    
    if abs(area_total) < 1e-10:
        return 1.0/3.0, 1.0/3.0, 1.0/3.0
    
    w1 = _det3(pt, v2, v3) / area_total
    w2 = _det3(v1, pt, v3) / area_total
    w3 = _det3(v1, v2, pt) / area_total
    
    return w1, w2, w3

def _check_bari(w1, w2, w3, eps=1e-6):
    """
    Testa inclusão de ponto no triângulo usando baricêntricas (com tolerância).
    """
    if w1 >= -eps and w2 >= -eps and w3 >= -eps:
        if w1 <= 1.0 + eps and w2 <= 1.0 + eps and w3 <= 1.0 + eps:
            return True
    return False

def _tri_bbox(tri, W, H):
    """
    Retorna bounding box inteiro (xmin,xmax,ymin,ymax), recortado ao domínio [0..W-1],[0..H-1].
    """
    xs = tri[:, 0]
    ys = tri[:, 1]
    
    xmin = int(np.floor(xs.min()))
    xmax = int(np.ceil(xs.max()))
    ymin = int(np.floor(ys.min()))
    ymax = int(np.ceil(ys.max()))
    
    if xmin < 0:
        xmin = 0
    if xmax > W - 1:
        xmax = W - 1
    if ymin < 0:
        ymin = 0
    if ymax > H - 1:
        ymax = H - 1
    
    return xmin, xmax, ymin, ymax

def _amostra_bilinear(img_float, x, y):
    """
    Amostragem bilinear em (x,y) com clamp nas bordas.
    img_float: (H,W,3) float32 [0,1] — retorna vetor (3,).
    """
    H, W = img_float.shape[:2]
    
    x = np.clip(x, 0, W - 1)
    y = np.clip(y, 0, H - 1)
    
    x0 = int(np.floor(x))
    x1 = x0 + 1
    if x1 > W - 1:
        x1 = W - 1
    y0 = int(np.floor(y))
    y1 = y0 + 1
    if y1 > H - 1:
        y1 = H - 1
    
    wx = x - x0
    wy = y - y0
    
    result = (1 - wx) * (1 - wy) * img_float[y0, x0] + wx * (1 - wy) * img_float[y0, x1] + (1 - wx) * wy * img_float[y1, x0] + wx * wy * img_float[y1, x1]
    
    return result

def gera_frame(A, B, pA, pB, triangles, alfa, beta):
    """
    Gera um frame intermediário por morphing com warping por triângulos.
    - A,B: imagens (H,W,3) float32 em [0,1]
    - pA,pB: (N,2) pontos correspondentes
    - triangles: (M,3) índices de triângulos
    - alfa: controla geometria (0=A, 1=B)
    - beta:  controla mistura de cores (0=A, 1=B)
    Retorna (H,W,3) float32 em [0,1].
    """
    H, W = A.shape[:2]
    
    pT = (1.0 - alfa) * pA + alfa * pB
    
    output = np.zeros((H, W, 3), dtype=np.float32)
    
    for tri_idx in triangles:
        tri_T = pT[tri_idx]
        
        tri_A = pA[tri_idx]
        tri_B = pB[tri_idx]
        
        xmin, xmax, ymin, ymax = _tri_bbox(tri_T, W, H)
        
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                pt = np.array([x, y], dtype=np.float32)
                
                w1, w2, w3 = _transf_baricentrica(pt, tri_T)
                
                if _check_bari(w1, w2, w3):
                    pt_A = w1 * tri_A[0] + w2 * tri_A[1] + w3 * tri_A[2]
                    
                    pt_B = w1 * tri_B[0] + w2 * tri_B[1] + w3 * tri_B[2]
                    
                    cor_A = _amostra_bilinear(A, pt_A[0], pt_A[1])
                    cor_B = _amostra_bilinear(B, pt_B[0], pt_B[1])
                    
                    cor_final = (1.0 - beta) * cor_A + beta * cor_B
                    
                    output[y, x] = cor_final
    
    return output
