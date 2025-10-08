# ============================================================
# TP3 - Red de Hopfield (prototipo 10x10)
# Autora: Analía Perullini
# Descripción:
#   - Memorizo un patrón sencillo (un aro cuadrado 10x10).
#   - Le meto ruido (huecos y puntitos de basura).
#   - La red de Hopfield intenta recuperar el patrón original.
#   - Muestro iteraciones y energía, y grabo todo en salida_tp3.txt
# NOTA: No uso librerías externas. Todo con listas y for.
# ============================================================

import random
random.seed(1)  # siempre igual para poder repetir resultados

# -------------------- utilidades básicas --------------------

def a_lista(matriz):
    """Aplano la matriz 2D a una lista 1D."""
    plano = []
    for fila in matriz:
        for e in fila:
            plano.append(e)
    return plano

def a_matriz(vector, n):
    """Transformo una lista 1D en una matriz n x n."""
    matriz = []
    i = 0
    for _ in range(n):
        matriz.append(vector[i:i+n])
        i += n
    return matriz

def signo(x):
    """Función de activación binaria {-1,+1}."""
    if x >= 0:
        return 1
    else:
        return -1

# Para que la salida quede también en un TXT (UTF-8)
_log = open('salida_tp3.txt', 'w', encoding='utf-8')

def escribir(*args):
    """Escribo el mismo texto en consola y en el archivo."""
    texto = " ".join(str(a) for a in args)
    print(texto)
    print(texto, file=_log)

def imprimir_matriz_binaria(m, on='#', off='.'):
    """Muestra la matriz con # y . (ASCII, sin problemas de codificación)."""
    for fila in m:
        linea = ""
        for x in fila:
            linea += on if x == 1 else off
        print(linea)
        print(linea, file=_log)
    print()
    print("", file=_log)

def energia(W, s):
    """Energía del estado s bajo la matriz de pesos W (solo para ver convergencia)."""
    total = 0.0
    n = len(s)
    for i in range(n):
        for j in range(n):
            total += W[i][j] * s[i] * s[j]
    return -0.5 * total

# -------------------- Red de Hopfield (versión simple) --------------------

class Hopfield:
    def __init__(self, cantidad_neuronas):
        self.n = cantidad_neuronas
        # matriz de pesos (n x n) inicializada en 0
        self.W = []
        for _ in range(self.n):
            self.W.append([0.0] * self.n)

    def entrenar_hebb(self, patrones):
        # Sumo p_i * p_j para cada patrón (sin autoconexiones i==j)
        for p in patrones:
            for i in range(self.n):
                for j in range(self.n):
                    if i != j:
                        self.W[i][j] += p[i] * p[j]
        # Normalizo por la cantidad de patrones
        k = float(len(patrones))
        for i in range(self.n):
            for j in range(self.n):
                self.W[i][j] = self.W[i][j] / k

    def actualizar_asincrono(self, estado, vueltas=1):
        # Actualiza neurona por neurona en orden aleatorio
        s = estado[:]  # copia
        indices = list(range(self.n))
        for _ in range(vueltas):
            random.shuffle(indices)
            for i in indices:
                suma = 0.0
                for j in range(self.n):
                    suma += self.W[i][j] * s[j]
                s[i] = signo(suma)
        return s

# -------------------- Escenario del TP (10 x 10) --------------------

tamaño = 10

# Patrón de referencia: “aro cuadrado” (borde de un cuadrado)
referencia = []
for y in range(tamaño):
    fila = []
    for x in range(tamaño):
        fila.append(-1)  # fondo
    referencia.append(fila)

for y in range(2, 8):
    for x in range(2, 8):
        if y == 2 or y == 7 or x == 2 or x == 7:
            referencia[y][x] = 1

# Variante circular (si la querés usar, descomentá este bloque):
# referencia = [[-1]*tamaño for _ in range(tamaño)]
# cx = cy = tamaño // 2
# R_ext, R_int = 4, 3
# for y in range(tamaño):
#     for x in range(tamaño):
#         d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
#         if R_int*R_int <= d2 <= R_ext*R_ext:
#             referencia[y][x] = 1

# Armo una versión con ruido: saco algunos pixeles del borde y meto puntos sueltos
ruidosa = []
for fila in referencia:
    ruidosa.append(fila[:])  # copia simple

# “Huecos” en el borde
huecos = [(2,4), (3,2), (6,7), (7,5), (4,7)]
for (yy, xx) in huecos:
    ruidosa[yy][xx] = -1

# Basura aleatoria dentro/afuera
basura = [(1,1), (1,8), (8,1), (5,5), (4,4)]
for (yy, xx) in basura:
    ruidosa[yy][xx] = 1

# -------------------- Ejecución del prototipo --------------------

try:
    escribir("Referencia (10x10):")
    imprimir_matriz_binaria(referencia)

    escribir("Imagen ruidosa (entrada):")
    imprimir_matriz_binaria(ruidosa)

    v_ref = a_lista(referencia)
    v_in  = a_lista(ruidosa)

    red = Hopfield(tamaño * tamaño)
    red.entrenar_hebb([v_ref])  # memorizo solo la referencia

    estado = v_in[:]
    escribir("Energía inicial:", f"{energia(red.W, estado):.2f}")

    # Hago 3 iteraciones (si querés, probá con 4 o 5)
    for vuelta in range(1, 4):
        estado = red.actualizar_asincrono(estado, vueltas=1)
        escribir(f"Iteración {vuelta}:")
        imprimir_matriz_binaria(a_matriz(estado, tamaño))
        escribir("Energía:", f"{energia(red.W, estado):.2f}")

    escribir("Resultado final:")
    imprimir_matriz_binaria(a_matriz(estado, tamaño))

    # Distancia de Hamming contra la referencia (0 = idéntico)
    diferencias = 0
    for i in range(tamaño * tamaño):
        if estado[i] != v_ref[i]:
            diferencias += 1

    escribir(f"Distancia Hamming contra referencia = {diferencias} (0 es perfecto)")

finally:
    _log.close()
