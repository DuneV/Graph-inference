
# BLOQUE 1: IMPORTS Y CONFIGURACIÓN

import cv2
import numpy as np
import json
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import Counter

VIDEO_PATH  = "cocina.mp4"
OUTPUT_DIR  = Path("primitivos_output")

OBJETOS_INTERES = [
    "knife", "cutting board", "onion", "carrot",
    "pot", "pan", "spoon", "bowl", "tomato",
]

UMBRAL_ASOCIACION  = 0.25   # distancia normalizada wrist → bbox centroid
MIN_FRAMES_MUESTRA = 15     # segmento más corto que se considera una muestra
R2_MINIMO          = 0.75   # calidad mínima del ajuste canónico

OUTPUT_DIR.mkdir(exist_ok=True)


# BLOQUE 2: DETECCIÓN DE CORTES (PySceneDetect)


from scenedetect import detect, ContentDetector

def detectar_clips(video_path: str) -> List[Tuple[int, int]]:
    """
    Detecta cortes de cámara y devuelve [(frame_inicio, frame_fin), ...]
    por cada clip continuo. threshold=27 funciona bien para cocina.
    """
    escenas = detect(video_path, ContentDetector(threshold=27.0))
    clips = [(e[0].get_frames(), e[1].get_frames()) for e in escenas]
    print(f"[B2] {len(clips)} clips detectados en '{video_path}'")
    for i, (s, e) in enumerate(clips):
        print(f"     Clip {i:02d}: frames {s}→{e}  ({e-s} frames)")
    return clips

# BLOQUE 3: YOLO-WORLD + BYTETRACK (detección de objetos)

from ultralytics import YOLO
import supervision as sv
 
def inicializar_yolo(objetos: List[str]):
    modelo  = YOLO("yolov8l-worldv2.pt")
    modelo.set_classes(objetos)
 
    tracker = sv.ByteTrack(
        track_activation_threshold=0.25,
        lost_track_buffer=30,
        minimum_matching_threshold=0.8,
        frame_rate=30,
    )
    print(f"[B3] YOLO-World listo | clases: {objetos}")
    return modelo, tracker

@dataclass
class DeteccionObjeto:
    frame    : int
    track_id : int
    clase    : str
    bbox     : Tuple[float, float, float, float]  # x1,y1,x2,y2 normalizados
    centroide: Tuple[float, float]                # cx, cy normalizados
 
def detectar_objetos_clip(
    cap: cv2.VideoCapture,
    frame_inicio: int,
    frame_fin: int,
    modelo,
    tracker,
    h: int, w: int,
) -> List[DeteccionObjeto]:
    """
    Corre YOLO-World + ByteTrack sobre un clip.
    ByteTrack mantiene track_id estable aunque el objeto se ocluya brevemente.
    """
    detecciones = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_inicio)
 
    for frame_idx in range(frame_inicio, frame_fin):
        ok, frame = cap.read()
        if not ok:
            break
 
        resultados = modelo(frame, verbose=False)[0]
        sv_dets    = sv.Detections.from_ultralytics(resultados)
        sv_dets    = tracker.update_with_detections(sv_dets)
 
        for i in range(len(sv_dets)):
            x1, y1, x2, y2 = sv_dets.xyxy[i]
            clase    = modelo.names[int(sv_dets.class_id[i])]
            track_id = int(sv_dets.tracker_id[i]) if sv_dets.tracker_id is not None else -1
 
            # Normalizar a [0, 1]
            bbox_norm = (x1/w, y1/h, x2/w, y2/h)
            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
 
            detecciones.append(DeteccionObjeto(
                frame=frame_idx,
                track_id=track_id,
                clase=clase,
                bbox=bbox_norm,
                centroide=(cx, cy),
            ))
 
    return detecciones

# BLOQUE 4: EXTRACCIÓN DE WRIST (MediaPipe Pose)

import mediapipe as mp
import mediapipe.python.solutions.pose as mp_pose

 
@dataclass
class WristData:
    frame      : int
    mano       : str    # "left" | "right"
    x          : float  # normalizado [0,1]
    y          : float  # normalizado [0,1]
    z_mp       : float  # z relativa de MediaPipe (referencia, no métrica)
    visibilidad: float
 
def extraer_wrists_clip(
    cap: cv2.VideoCapture,
    frame_inicio: int,
    frame_fin: int,
    umbral_vis: float = 0.6,
) -> List[WristData]:
    """
    Extrae posición de ambas muñecas frame a frame.
    Filtra frames con baja visibilidad (oclusión o fuera de cuadro).
 
    Índices MediaPipe: LEFT_WRIST=15, RIGHT_WRIST=16
    """
    wrists = []
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
 
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_inicio)
 
    for frame_idx in range(frame_inicio, frame_fin):
        ok, frame = cap.read()
        if not ok:
            break
 
        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = pose.process(rgb)
 
        if resultado.pose_landmarks is None:
            continue
 
        lm = resultado.pose_landmarks.landmark
 
        for mano, idx in [("left", 15), ("right", 16)]:
            p = lm[idx]
            if p.visibility < umbral_vis:
                continue
            wrists.append(WristData(
                frame=frame_idx, mano=mano,
                x=p.x, y=p.y, z_mp=p.z,
                visibilidad=p.visibility,
            ))
 
    pose.close()
    return wrists

# BLOQUE 5: PROFUNDIDAD EN WRIST (DepthAnything v2)

import torch
 
def cargar_depth_anything():
    """
    Carga DepthAnything v2-Small (~100 MB).
    Encoder 'vits' corre a ~25 fps en GPU modesta, ~5 fps en CPU.
 
    Repositorio: https://github.com/DepthAnything/Depth-Anything-V2
    Checkpoint : depth_anything_v2_vits.pth (carpeta checkpoints/)
    """
    # Asegúrate de tener el repo en el PYTHONPATH
    sys.path.insert(0, "Depth-Anything-V2")
    from depth_anything_v2.dpt import DepthAnythingV2
 
    cfg = {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(
        torch.load("Depth-Anything-V2/checkpoints/depth_anything_v2_vits.pth", map_location="cpu")
    )
    model.eval()
 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[B5] DepthAnything v2-Small cargado | device: {device}")
    return model.to(device), device
 
def enriquecer_wrists_con_profundidad(
    cap: cv2.VideoCapture,
    wrists: List[WristData],
    depth_model,
    device: str,
    h: int, w: int,
) -> np.ndarray:
    """
    Para cada WristData, muestrea el mapa de profundidad en el píxel exacto
    de la muñeca. Procesa cada frame una sola vez aunque haya dos muñecas.
 
    La profundidad se normaliza a [0,1] dentro del clip para que sea
    comparablemente relativa aunque la escala cambie entre clips.
 
    Devuelve array (N, 5): [x_norm, y_norm, z_depth, frame, es_derecha]
    """
    # Agrupar por frame para no procesar el mismo frame dos veces
    frames_unicos = sorted(set(wr.frame for wr in wrists))
    depth_por_frame: Dict[int, np.ndarray] = {}
 
    for frame_idx in frames_unicos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
 
        with torch.no_grad():
            dmap = depth_model.infer_image(frame)  # (H, W)
 
        # Normalizar depth relativo dentro del clip
        dmap = (dmap - dmap.min()) / (dmap.max() - dmap.min() + 1e-6)
        depth_por_frame[frame_idx] = dmap
 
    filas = []
    for wr in wrists:
        if wr.frame not in depth_por_frame:
            continue
 
        dmap = depth_por_frame[wr.frame]
        px   = int(np.clip(wr.x * w, 0, w - 1))
        py   = int(np.clip(wr.y * h, 0, h - 1))
        z    = float(dmap[py, px])
 
        filas.append([wr.x, wr.y, z, wr.frame, float(wr.mano == "right")])
 
    return np.array(filas)  # (N, 5)

# BLOQUE 6: NORMALIZACIÓN — COORDS. RELATIVAS AL OBJETO

def normalizar_relativo_objeto(
    trayectoria: np.ndarray,           # (N, 5)
    detecciones: List[DeteccionObjeto],
    clase_objeto: str,
) -> np.ndarray:
    """
    Expresa el wrist relativo al centroide del objeto de interés.
 
        wrist_rel[t] = wrist[t] − centroide_objeto[t]
 
    Esto hace la trayectoria invariante a la posición de la cámara:
    aunque la cámara se mueva entre clips, la relación espacial
    wrist↔objeto se preserva en coordenadas normalizadas.
 
    Para frames donde no hay detección, se interpola al frame más cercano.
    """
    centroides: Dict[int, Tuple[float, float]] = {}
    for det in detecciones:
        if det.clase == clase_objeto and det.frame not in centroides:
            centroides[det.frame] = det.centroide
 
    if not centroides:
        return trayectoria  # sin objeto de referencia, devolver sin cambios
 
    frames_ref = sorted(centroides.keys())
    traj_rel   = trayectoria.copy()
 
    for i, fila in enumerate(trayectoria):
        frame = int(fila[3])
        # Buscar frame de referencia más cercano (interpolación vecino)
        idx_cercano = int(np.argmin([abs(f - frame) for f in frames_ref]))
        cx, cy = centroides[frames_ref[idx_cercano]]
        traj_rel[i, 0] -= cx
        traj_rel[i, 1] -= cy
        # z ya es relativa dentro del clip (normalizada en Bloque 5)
 
    return traj_rel

# BLOQUE 7: ASOCIACIÓN WRIST ↔ OBJETO + SEGMENTACIÓN

@dataclass
class MuestraPrimitivo:
    clip_id        : int
    objeto         : str
    track_id       : int
    mano           : str
    trayectoria    : np.ndarray   # (T, 3): x_rel, y_rel, z_rel
    duracion_frames: int
    etiqueta       : Optional[str] = None   # asignada por clustering
 
def construir_muestras(
    clip_id    : int,
    trayectoria: np.ndarray,            # (N, 5)
    detecciones: List[DeteccionObjeto],
    umbral     : float = UMBRAL_ASOCIACION,
) -> List[MuestraPrimitivo]:
    """
    Para cada frame de la trayectoria, busca el objeto más cercano.
    Agrupa frames consecutivos con el mismo objeto en una MuestraPrimitivo.
 
    El segmento solo se guarda si dura al menos MIN_FRAMES_MUESTRA frames,
    para descartar interacciones accidentales o de tránsito.
    """
    det_por_frame: Dict[int, List[DeteccionObjeto]] = {}
    for det in detecciones:
        det_por_frame.setdefault(det.frame, []).append(det)
 
    muestras: List[MuestraPrimitivo] = []
    segmento: List[np.ndarray]       = []
    objeto_actual = None
    track_actual  = -1
    mano_actual   = "right"
 
    def guardar_segmento():
        if len(segmento) >= MIN_FRAMES_MUESTRA and objeto_actual is not None:
            muestras.append(MuestraPrimitivo(
                clip_id=clip_id,
                objeto=objeto_actual,
                track_id=track_actual,
                mano=mano_actual,
                trayectoria=np.array(segmento),
                duracion_frames=len(segmento),
            ))
 
    for fila in trayectoria:
        x, y, z, frame = fila[0], fila[1], fila[2], int(fila[3])
        mano = "right" if fila[4] > 0.5 else "left"
 
        dets_frame    = det_por_frame.get(frame, [])
        objeto_cercano = None
        track_cercano  = -1
        dist_min       = umbral
 
        for det in dets_frame:
            cx, cy = det.centroide
            dist   = np.hypot(x - cx, y - cy)
            if dist < dist_min:
                dist_min       = dist
                objeto_cercano = det.clase
                track_cercano  = det.track_id
 
        if objeto_cercano == objeto_actual:
            segmento.append(np.array([x, y, z]))
        else:
            guardar_segmento()
            segmento      = [np.array([x, y, z])]
            objeto_actual = objeto_cercano
            track_actual  = track_cercano
            mano_actual   = mano
 
    guardar_segmento()
    return muestras


# BLOQUE 8: KNN + DTW (clustering de primitivos)

from dtaidistance import dtw_ndim
from sklearn.cluster import AgglomerativeClustering
 
def distancia_dtw_3d(a: np.ndarray, b: np.ndarray) -> float:
    """
    DTW multidimensional (x, y, z) sobre dos trayectorias de largo variable.
    dtaidistance maneja automáticamente longitudes distintas.
    """
    return dtw_ndim.distance(a.astype(np.double), b.astype(np.double), ndim=3)
 
def construir_matriz_distancias(muestras: List[MuestraPrimitivo]) -> np.ndarray:
    n = len(muestras)
    D = np.zeros((n, n))
 
    for i in range(n):
        for j in range(i + 1, n):
            d          = distancia_dtw_3d(muestras[i].trayectoria,
                                           muestras[j].trayectoria)
            D[i, j]    = d
            D[j, i]    = d
 
    print(f"[B8] Matriz DTW {n}×{n} calculada")
    return D
 
def clustering_primitivos(
    muestras         : List[MuestraPrimitivo],
    matriz_distancias: np.ndarray,
    k                : int = 5,
) -> np.ndarray:
    """
    Clustering jerárquico (linkage='average') sobre la matriz DTW precomputada.
    Más robusto que KMeans para series temporales de longitud variable.
 
    n_clusters se estima como len(muestras) // k, mínimo 2.
    """
    n_clusters = max(2, len(muestras) // k)
    modelo     = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="precomputed",
        linkage="average",
    )
    etiquetas = modelo.fit_predict(matriz_distancias)
 
    for i, muestra in enumerate(muestras):
        muestra.etiqueta = f"cluster_{etiquetas[i]}"
 
    print(f"[B8] {n_clusters} clusters encontrados:")
    for c in range(n_clusters):
        miembros = [m for m in muestras if m.etiqueta == f"cluster_{c}"]
        objetos  = set(m.objeto for m in miembros)
        print(f"     cluster_{c}: {len(miembros)} muestras | objetos: {objetos}")
 
    return etiquetas

# BLOQUE 9: AJUSTE DE FUNCIÓN CANÓNICA POR CLUSTER

from scipy.optimize import curve_fit
from scipy.signal import find_peaks
 
# Catálogo de funciones canónicas con parámetros iniciales
FUNCIONES_CANONICAS: Dict[str, Tuple] = {
    "sinusoidal": (
        lambda t, A, omega, phi, offset: A * np.sin(omega * t + phi) + offset,
        [0.1, 2*np.pi, 0.0, 0.0],
        ["A", "omega", "phi", "offset"],
    ),
    "minimum_jerk": (
        lambda t, x0, xf, T: x0 + (xf - x0) * (
            10*(t/T)**3 - 15*(t/T)**4 + 6*(t/T)**5
        ),
        [0.0, 1.0, 1.0],
        ["x0", "xf", "T"],
    ),
    "lineal": (
        lambda t, v, x0: v * t + x0,
        [0.1, 0.0],
        ["v", "x0"],
    ),
    "exponencial": (
        lambda t, A, tau, offset: A * (1 - np.exp(-t / (tau + 1e-6))) + offset,
        [1.0, 0.5, 0.0],
        ["A", "tau", "offset"],
    ),
}
 
def ajustar_funcion_canonica(trayectoria_media: np.ndarray) -> Dict:
    """
    Recibe la trayectoria promedio del cluster (T, 3) y ajusta cada función
    canónica sobre el eje con mayor varianza (eje principal del movimiento).
 
    Heurísticas previas:
      - Si hay ≥2 picos → el movimiento es oscilatorio → preferir sinusoidal
      - Si no hay oscilación → ignorar sinusoidal, preferir minimum_jerk
 
    Devuelve el mejor ajuste con R² y los parámetros encontrados.
    """
    T_frames  = len(trayectoria_media)
    t         = np.linspace(0, 1, T_frames)
 
    # Eje con mayor varianza = eje principal del primitivo
    varianzas      = np.var(trayectoria_media, axis=0)
    eje_principal  = int(np.argmax(varianzas))
    y              = trayectoria_media[:, eje_principal]
 
    # Detección de oscilación
    peaks, _       = find_peaks(y, prominence=0.02)
    es_oscilatoria = len(peaks) >= 2
 
    resultados = {}
    for nombre, (func, p0, _) in FUNCIONES_CANONICAS.items():
        if nombre == "minimum_jerk" and es_oscilatoria:
            continue
        if nombre == "sinusoidal" and not es_oscilatoria:
            continue
 
        try:
            params, _ = curve_fit(func, t, y, p0=p0, maxfev=10_000)
            y_pred    = func(t, *params)
            ss_res    = np.sum((y - y_pred) ** 2)
            ss_tot    = np.sum((y - y.mean()) ** 2)
            r2        = 1.0 - ss_res / (ss_tot + 1e-9)
 
            resultados[nombre] = {
                "params": params.tolist(),
                "r2"    : float(r2),
                "eje"   : ["x", "y", "z"][eje_principal],
                "n_ciclos": int(len(peaks)) if nombre == "sinusoidal" else None,
            }
        except Exception:
            continue
 
    if not resultados:
        return {"funcion": "desconocida", "r2": 0.0}
 
    mejor_nombre, mejor_info = max(resultados.items(), key=lambda kv: kv[1]["r2"])
    return {"funcion": mejor_nombre, **mejor_info}
 
def ajustar_todos_los_clusters(muestras: List[MuestraPrimitivo]) -> Dict[str, Dict]:
    """
    Para cada cluster calcula la trayectoria media (promedio por eje con
    padding al largo máximo) y ajusta la función canónica.
    """
    clusters: Dict[str, Dict] = {}
    etiquetas_unicas = sorted(set(m.etiqueta for m in muestras if m.etiqueta))
 
    for etiqueta in etiquetas_unicas:
        miembros     = [m for m in muestras if m.etiqueta == etiqueta]
        trayectorias = [m.trayectoria for m in miembros]
 
        # Trayectoria media: padding al largo máximo → promedio por eje
        max_len    = max(len(t) for t in trayectorias)
        media_ejes = []
        for eje in range(3):
            series    = [t[:, eje] for t in trayectorias]
            padded    = [np.pad(s, (0, max_len - len(s)), mode='edge') for s in series]
            media_ejes.append(np.mean(padded, axis=0))
 
        trayectoria_media = np.stack(media_ejes, axis=1)  # (max_len, 3)
 
        ajuste  = ajustar_funcion_canonica(trayectoria_media)
        objetos = list(set(m.objeto for m in miembros))
 
        clusters[etiqueta] = {
            "n_muestras"       : len(miembros),
            "objetos"          : objetos,
            "trayectoria_media": trayectoria_media,
            **ajuste,
        }
 
        r2_str = f"R²={ajuste.get('r2', 0):.3f}"
        print(f"[B9] {etiqueta}: {ajuste['funcion']} {r2_str} | objetos: {objetos}")
 
    return clusters

# BLOQUE 10: LIBRERÍA DE PRIMITIVOS PARAMETRIZADOS

@dataclass
class PrimitivoRobot:
    """
    Primitivo de movimiento identificado y ajustado.
 
    Una vez en la librería, se puede ejecutar con parámetros distintos
    a los extraídos del video para adaptar velocidad, amplitud o duración.
    """
    nombre            : str
    funcion           : str
    params            : Dict[str, float]
    objetos_asociados : List[str]
    eje_principal     : str
    r2                : float
    n_muestras        : int
    n_ciclos          : Optional[int] = None
 
    def ejecutar(self, n_frames: int = 60, **overrides) -> np.ndarray:
        """
        Genera la trayectoria 1D del wrist sobre el eje principal.
        Los overrides permiten modificar cualquier parámetro en tiempo real.
 
        Ejemplo:
            primitivo_picar.ejecutar(A=0.08, omega=8.0, n_frames=120)
 
        La trayectoria resultante se pasa al solver FK del robot.
        """
        p = {**self.params, **overrides}
        t = np.linspace(0, 1, n_frames)
 
        if self.funcion == "sinusoidal":
            return p["A"] * np.sin(p["omega"] * t + p["phi"]) + p["offset"]
 
        elif self.funcion == "minimum_jerk":
            x0, xf = p["x0"], p["xf"]
            return x0 + (xf - x0) * (10*t**3 - 15*t**4 + 6*t**5)
 
        elif self.funcion == "lineal":
            return p["v"] * t + p["x0"]
 
        elif self.funcion == "exponencial":
            return p["A"] * (1 - np.exp(-t / (p["tau"] + 1e-6))) + p["offset"]
 
        return np.zeros(n_frames)  # fallback
 
    def resumen(self) -> str:
        params_str = ", ".join(f"{k}={v:.3f}" for k, v in self.params.items())
        return (
            f"Primitivo '{self.nombre}' | {self.funcion}({params_str}) | "
            f"eje={self.eje_principal} | R²={self.r2:.3f} | "
            f"n={self.n_muestras} muestras | objetos={self.objetos_asociados}"
        )
 
 
# Heurística para nombrar clusters automáticamente
# → editar manualmente tras revisar qué detectó el pipeline
HEURISTICAS_NOMBRE = {
    ("knife",         "sinusoidal")   : "picar",
    ("cutting board", "sinusoidal")   : "picar",
    ("spoon",         "sinusoidal")   : "batir",
    ("bowl",          "sinusoidal")   : "revolver",
    ("pot",           "minimum_jerk") : "reach_olla",
    ("pan",           "minimum_jerk") : "reach_sarten",
    ("bowl",          "lineal")       : "drag_bowl",
    ("carrot",        "minimum_jerk") : "reach_zanahoria",
}
 
def construir_libreria(clusters: Dict[str, Dict]) -> Dict[str, "PrimitivoRobot"]:
    libreria: Dict[str, PrimitivoRobot] = {}
 
    for etiqueta, info in clusters.items():
        r2 = info.get("r2", 0.0)
        if info["funcion"] == "desconocida" or r2 < R2_MINIMO:
            print(f"[B10] {etiqueta} descartado (R²={r2:.2f} < {R2_MINIMO})")
            continue
 
        # Asignar nombre semántico por heurística
        nombre = etiqueta
        for objeto in info["objetos"]:
            clave = (objeto, info["funcion"])
            if clave in HEURISTICAS_NOMBRE:
                nombre = HEURISTICAS_NOMBRE[clave]
                break
 
        # Mapear parámetros a nombres
        _, _, nombres_p = FUNCIONES_CANONICAS.get(info["funcion"],
                                                   (None, None, []))
        params_dict = dict(zip(nombres_p, info.get("params", [])))
 
        libreria[nombre] = PrimitivoRobot(
            nombre=nombre,
            funcion=info["funcion"],
            params=params_dict,
            objetos_asociados=info["objetos"],
            eje_principal=info.get("eje", "z"),
            r2=r2,
            n_muestras=info["n_muestras"],
            n_ciclos=info.get("n_ciclos"),
        )
 
        print(f"[B10] ✓ {libreria[nombre].resumen()}")
 
    return libreria

# BLOQUE 11: MAIN — ORQUESTADOR

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se puede abrir el video: {VIDEO_PATH}")
 
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[MAIN] Video: {w}×{h} @ {fps:.1f} fps")
 
    # ── Cargar modelos ─────────────────────────────────────────
    yolo, tracker   = inicializar_yolo(OBJETOS_INTERES)
    depth_model, device = cargar_depth_anything()
 
    # ── Detección de clips ─────────────────────────────────────
    clips = detectar_clips(VIDEO_PATH)
 
    # ── Procesamiento clip a clip ──────────────────────────────
    todas_las_muestras: List[MuestraPrimitivo] = []
 
    for clip_id, (f_ini, f_fin) in enumerate(clips):
        print(f"\n[MAIN] === Clip {clip_id:02d} (frames {f_ini}→{f_fin}) ===")
 
        # Objetos
        detecciones = detectar_objetos_clip(cap, f_ini, f_fin, yolo, tracker, h, w)
        if not detecciones:
            print("       Sin detecciones de objetos, saltando.")
            continue
 
        # Wrists (x, y, z_mp)
        wrists = extraer_wrists_clip(cap, f_ini, f_fin)
        if not wrists:
            print("       Sin wrists detectados, saltando.")
            continue
 
        # Profundidad real en pixel de wrist
        trayectoria = enriquecer_wrists_con_profundidad(
            cap, wrists, depth_model, device, h, w
        )
 
        # Objeto más frecuente en el clip como referencia de normalización
        clase_ref = Counter(d.clase for d in detecciones).most_common(1)[0][0]
        trayectoria = normalizar_relativo_objeto(trayectoria, detecciones, clase_ref)
 
        # Segmentar y asociar
        muestras_clip = construir_muestras(clip_id, trayectoria, detecciones)
        print(f"       {len(muestras_clip)} muestras extraídas")
        todas_las_muestras.extend(muestras_clip)
 
    cap.release()
    print(f"\n[MAIN] Total de muestras: {len(todas_las_muestras)}")
 
    if len(todas_las_muestras) < 5:
        print("[MAIN] Pocas muestras. Añade más video y repite.")
        return
 
    # ── Clustering ─────────────────────────────────────────────
    print("\n[MAIN] Calculando matriz DTW (puede tardar)...")
    D = construir_matriz_distancias(todas_las_muestras)
    clustering_primitivos(todas_las_muestras, D, k=5)
 
    # ── Ajuste canónico ────────────────────────────────────────
    clusters = ajustar_todos_los_clusters(todas_las_muestras)
 
    # ── Librería de primitivos ─────────────────────────────────
    libreria = construir_libreria(clusters)
 
    # ── Serializar a JSON ──────────────────────────────────────
    output = {}
    for nombre, prim in libreria.items():
        output[nombre] = {
            "funcion" : prim.funcion,
            "params"  : prim.params,
            "objetos" : prim.objetos_asociados,
            "eje"     : prim.eje_principal,
            "r2"      : prim.r2,
            "n_ciclos": prim.n_ciclos,
        }
 
    json_path = OUTPUT_DIR / "libreria_primitivos.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
 
    print(f"\n[MAIN] Librería guardada en: {json_path}")
    print(f"[MAIN] Primitivos: {list(libreria.keys())}")
 
    # ── Ejemplo de uso ─────────────────────────────────────────
    print("\n── Ejemplo de ejecución de primitivos ──")
    for nombre, prim in libreria.items():
        # Usar parámetros extraídos del video
        traj = prim.ejecutar(n_frames=60)
        print(f"  {nombre}: trayectoria {traj.shape} | "
              f"min={traj.min():.3f} max={traj.max():.3f}")
 
        # Ejemplo con override de parámetros
        if prim.funcion == "sinusoidal":
            traj_custom = prim.ejecutar(A=0.05, omega=10.0, n_frames=90)
            print(f"    → con A=0.05, ω=10: {traj_custom.shape}")
 
 
if __name__ == "__main__":
    main()