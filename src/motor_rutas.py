# -*- coding: utf-8 -*-
"""
Motor de rutas del asistente Ruta Segura (Equipo 5 — Semillero de IA).

EJERCICIO ACADÉMICO: simula un simulacro de evacuación ante lahares del
Cotopaxi en el Valle de los Chillos. No reemplaza a los canales oficiales
(Secretaría de Gestión de Riesgos, Municipio, ECU 911).

Responsabilidades de este módulo (sin LLM, 100 % determinista):
  - Cargar los grafos de calles (a pie / vehículo) de OpenStreetMap.
  - Cargar las zonas de amenaza del Geoportal de Quito y filtrar SOLO las
    del volcán del escenario (properties.nam == "Cotopaxi"). Ese filtro es
    importante: el Parque La Carolina, por ejemplo, cae dentro de una zona
    de lahares secundarios del Guagua Pichincha; si no filtráramos por
    volcán, descartaríamos destinos válidos para el escenario del Cotopaxi.
  - Construir los grafos "seguros": sin las aristas que tocan la amenaza.
  - Problema 1 (ciudadano): Dijkstra multi-destino al punto seguro más
    cercano CON CUPO, evitando las zonas.
  - Problema 2 (brigada): recogida tipo TSP con capacidad desde la base
    (Parque La Armenia), varios viajes, prioridad a sillas de ruedas.
  - Mapas folium: comparación ruta con/sin zonas y rutas de brigada.
"""

from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import folium
import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import Point
from shapely.ops import unary_union

# ----------------------------------------------------------------------
# Rutas de archivos (relativas a la raíz del repositorio)
# ----------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "datos_mapa"
GRAFO_WALK = DATOS / "grafo_chillos_walk.graphml"
GRAFO_DRIVE = DATOS / "grafo_chillos_drive.graphml"
ZONAS_GEOJSON = DATOS / "zonas_amenaza_volcanica.geojson"
FICHAS_TXT = DATOS / "fichas_puntos_seguros.txt"
REGISTRO_PATH = RAIZ / "registro_evacuados.txt"

VOLCAN_ESCENARIO = "Cotopaxi"

# Parámetros del protocolo (secciones 5 y 6 del protocolo; 2, 5 y 6 del plan)
VEL_PIE_KMH = 4.0
VEL_PIE_REDUCIDA_KMH = 2.0
LIMITE_PIE_MIN = 30.0
VEL_VALLE_KMH = 25.0
VEL_AUTOPISTA_KMH = 40.0
MIN_ABORDAJE = 5.0
MIN_ABORDAJE_SILLA = 10.0
UMBRAL_VEHICULO_KM = 1.0  # silla de ruedas a más de 1 km -> vehículo

VEHICULOS = {
    # cupos en "puestos": una silla de ruedas ocupa 2 puestos (plan, sección 2)
    "camioneta doble cabina": 4,
    "furgoneta adaptada": 6,
}

# Lugares de referencia del ejercicio en el Valle de los Chillos.
# Coordenadas referenciales tomadas sobre el área que cubren los grafos
# (el agente de Lugares las usa cuando la persona da una referencia).
LUGARES_CONOCIDOS = {
    "mercado de conocoto": (-0.28740, -78.47790),
    "parque la armenia": (-0.270168, -78.470290),  # = PS-28 (base de brigadas)
    "san rafael": (-0.30540, -78.45320),
    "puente de san rafael": (-0.30260, -78.45800),
    "capelo": (-0.29750, -78.46110),
    "sangolqui": (-0.33080, -78.44950),
    "barrio selva alegre": (-0.32520, -78.45260),
    "el triangulo": (-0.29920, -78.45030),
    "avenida ilalo": (-0.29620, -78.46800),
    "ilalo": (-0.29620, -78.46800),
    "selva alegre": (-0.32520, -78.45260),
    "conocoto": (-0.28810, -78.47620),
}

CAMPOS_REGISTRO = ["nombre", "punto_recogida", "condicion",
                   "destino", "hora_llegada", "brigadista"]


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").strip()


def buscar_lugar(nombre: str):
    """Devuelve (lat, lon) de un lugar de referencia del ejercicio, o None."""
    clave = _normalizar(nombre)
    # primero la coincidencia más específica (clave más larga)
    for k, coords in sorted(LUGARES_CONOCIDOS.items(), key=lambda kv: -len(kv[0])):
        if k in clave or clave in k:
            return coords
    return None


# ----------------------------------------------------------------------
# Carga perezosa de datos pesados (una sola vez por proceso)
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def cargar_zonas():
    """GeoDataFrame con TODAS las zonas y el polígono (unión) del escenario."""
    zonas = gpd.read_file(ZONAS_GEOJSON)
    zonas_escenario = zonas[zonas["nam"] == VOLCAN_ESCENARIO]
    poligono = unary_union(zonas_escenario.geometry)
    return zonas, zonas_escenario, poligono


@lru_cache(maxsize=None)
def cargar_grafo(modo: str):
    """Carga el grafo 'walk' o 'drive' desde los .graphml incluidos."""
    ruta = GRAFO_WALK if modo == "walk" else GRAFO_DRIVE
    return ox.load_graphml(ruta)


@lru_cache(maxsize=None)
def cargar_grafo_seguro(modo: str):
    """Copia del grafo SIN las aristas que tocan la zona de amenaza.

    Con geopandas/shapely: pasamos las aristas a GeoDataFrame, cruzamos con
    el polígono de amenaza (sjoin, predicado 'intersects') y eliminamos esas
    aristas. También se eliminan los nodos que caen dentro de la zona.
    """
    _, _, poligono = cargar_zonas()
    G = cargar_grafo(modo).copy()
    aristas = ox.graph_to_gdfs(G, nodes=False, edges=True, fill_edge_geometry=True)
    peligro = gpd.GeoDataFrame(geometry=[poligono], crs=aristas.crs)
    tocan = gpd.sjoin(aristas, peligro, how="inner", predicate="intersects")
    G.remove_edges_from(tocan.index)
    nodos = ox.graph_to_gdfs(G, nodes=True, edges=False)
    dentro = nodos[nodos.geometry.within(poligono)]
    G.remove_nodes_from(dentro.index)
    return G


@lru_cache(maxsize=None)
def cargar_puntos_seguros():
    """Parsea las fichas y devuelve la lista de puntos seguros."""
    texto = FICHAS_TXT.read_text(encoding="utf-8")
    puntos = []
    for ficha in texto.split("---"):
        campos = dict(re.findall(r"^([A-Za-zÁÉÍÓÚáéíóú ()]+):\s*(.+)$",
                                 ficha, flags=re.MULTILINE))
        if "ID" in campos and "LATITUD" in campos:
            puntos.append({
                "id": campos["ID"].strip(),
                "nombre": campos.get("Nombre", "").strip(),
                "direccion": campos.get("Dirección", campos.get("Direccion", "")).strip(),
                "capacidad": int(campos.get("Capacidad (personas)", "0")),
                "lat": float(campos["LATITUD"]),
                "lon": float(campos["LONGITUD"]),
            })
    return puntos


def en_zona_amenaza(lat: float, lon: float) -> bool:
    """¿El punto cae dentro de la zona de amenaza del escenario?"""
    _, _, poligono = cargar_zonas()
    return poligono.contains(Point(lon, lat))


# ----------------------------------------------------------------------
# Cupos en vivo: capacidad de las fichas menos lo ya registrado
# ----------------------------------------------------------------------
def ocupacion_por_destino() -> dict:
    """Cuenta personas registradas por destino en registro_evacuados.txt."""
    ocupacion: dict = {}
    if REGISTRO_PATH.exists():
        for linea in REGISTRO_PATH.read_text(encoding="utf-8").splitlines():
            partes = [p.strip() for p in linea.split("|")]
            if len(partes) >= 6:
                destino = _normalizar(partes[5])
                silla = "silla" in _normalizar(partes[4])
                ocupacion[destino] = ocupacion.get(destino, 0) + (2 if silla else 1)
    return ocupacion


def cupo_disponible(punto: dict) -> int:
    ocupado = ocupacion_por_destino().get(_normalizar(punto["nombre"]), 0)
    return punto["capacidad"] - ocupado


# ----------------------------------------------------------------------
# Utilidades de grafo
# ----------------------------------------------------------------------
def _nodo_cercano(G, lat, lon):
    nodo = ox.distance.nearest_nodes(G, X=lon, Y=lat)
    d = ox.distance.great_circle(lat, lon, G.nodes[nodo]["y"], G.nodes[nodo]["x"])
    return nodo, d  # d en metros


def _minutos_vehiculo(G, ruta) -> float:
    """Tiempo en vehículo: 40 km/h en autopista, 25 km/h en calles del valle."""
    minutos = 0.0
    for u, v in zip(ruta[:-1], ruta[1:]):
        datos = min(G[u][v].values(), key=lambda d: d.get("length", 0))
        tipo = datos.get("highway", "")
        tipo = tipo[0] if isinstance(tipo, list) else tipo
        vel = VEL_AUTOPISTA_KMH if tipo in (
            "motorway", "trunk", "motorway_link", "trunk_link") else VEL_VALLE_KMH
        minutos += (datos.get("length", 0) / 1000.0) / vel * 60.0
    return minutos


def _longitud_km(G, ruta) -> float:
    metros = sum(min(G[u][v].values(), key=lambda d: d.get("length", 0))["length"]
                 for u, v in zip(ruta[:-1], ruta[1:]))
    return metros / 1000.0


def _instruccion_salida(lat, lon, G_seguro):
    """Si el origen está DENTRO de la zona: primera instrucción es salir de ella.

    Busca el nodo del grafo seguro más cercano (ya fuera de la amenaza) y
    devuelve (nodo_salida, texto_instruccion, distancia_km).
    """
    nodo, d = _nodo_cercano(G_seguro, lat, lon)
    y, x = G_seguro.nodes[nodo]["y"], G_seguro.nodes[nodo]["x"]
    rumbo = math.degrees(math.atan2(x - lon, y - lat)) % 360
    puntos_cardinales = ["norte", "noreste", "este", "sureste",
                         "sur", "suroeste", "oeste", "noroeste"]
    cardinal = puntos_cardinales[int(((rumbo + 22.5) % 360) // 45)]
    texto = (f"⚠️ Estás DENTRO de la zona de amenaza. PRIMERA INSTRUCCIÓN: "
             f"sal de la zona de inmediato caminando hacia el {cardinal} "
             f"(~{d/1000:.1f} km hasta la calle segura más cercana), "
             f"alejándote del cauce del río. Desde ahí sigue esta ruta:")
    return nodo, texto, d / 1000.0


# ----------------------------------------------------------------------
# PROBLEMA 1 — Ruta de evacuación del ciudadano (Dijkstra multi-destino)
# ----------------------------------------------------------------------
def ruta_evacuacion(origen: dict, a_pie: bool = True,
                    movilidad_reducida: bool = False,
                    personas: int = 1, con_geometria: bool = False) -> dict:
    """Ruta más corta al punto seguro con cupo más cercano, sin cruzar la amenaza.

    origen: {"lat": ..., "lon": ...} o {"lugar": "Mercado de Conocoto"}.
    Devuelve un dict con destino, distancia, minutos, cumplimiento del
    límite de 30 minutos y recomendaciones del protocolo.
    """
    if "lugar" in origen and ("lat" not in origen or origen.get("lat") is None):
        coords = buscar_lugar(origen["lugar"])
        if coords is None:
            return {"error": f"No ubico el lugar '{origen['lugar']}'. "
                             "Dame una referencia conocida o coordenadas."}
        origen = {"lat": coords[0], "lon": coords[1], "lugar": origen["lugar"]}

    lat, lon = float(origen["lat"]), float(origen["lon"])
    modo = "walk" if a_pie else "drive"
    G = cargar_grafo_seguro(modo)

    aviso_zona = None
    if en_zona_amenaza(lat, lon):
        nodo_origen, aviso_zona, _ = _instruccion_salida(lat, lon, G)
    else:
        nodo_origen, d0 = _nodo_cercano(G, lat, lon)
        if d0 > 1500:
            return {"error": "El origen está fuera del área que cubre el mapa "
                             "del ejercicio (Valle de los Chillos)."}

    # Dijkstra UNA sola vez desde el origen hacia todos los nodos (multi-destino)
    distancias = nx.single_source_dijkstra_path_length(G, nodo_origen, weight="length")

    candidatos = []
    for p in cargar_puntos_seguros():
        nodo_p, d_acceso = _nodo_cercano(G, p["lat"], p["lon"])
        if d_acceso > 1200:        # el punto queda fuera del área del grafo
            continue
        if nodo_p in distancias:
            candidatos.append((distancias[nodo_p] / 1000.0, nodo_p, p))
    candidatos.sort(key=lambda c: c[0])

    if not candidatos:
        return {"error": "Ningún punto seguro del listado es alcanzable por "
                         "calles seguras desde este origen."}

    sin_cupo = []
    eleccion = None
    for dist_km, nodo_p, p in candidatos:
        if cupo_disponible(p) >= (2 if movilidad_reducida else 1) * personas:
            eleccion = (dist_km, nodo_p, p)
            break
        sin_cupo.append(p["nombre"])
    if eleccion is None:
        return {"error": "Ningún punto seguro alcanzable tiene cupo disponible. "
                         "Repórtalo al centro de coordinación / ECU 911.",
                "sin_cupo": sin_cupo}

    dist_km, nodo_destino, punto = eleccion
    ruta = nx.shortest_path(G, nodo_origen, nodo_destino, weight="length")

    if a_pie:
        vel = VEL_PIE_REDUCIDA_KMH if movilidad_reducida else VEL_PIE_KMH
        minutos = dist_km / vel * 60.0
    else:
        minutos = _minutos_vehiculo(G, ruta)

    res = {
        "origen": origen.get("lugar", f"({lat:.5f}, {lon:.5f})"),
        "destino": punto["nombre"],
        "destino_id": punto["id"],
        "direccion_destino": punto["direccion"],
        "cupo_disponible": cupo_disponible(punto),
        "distancia_km": round(dist_km, 2),
        "minutos": round(minutos, 1),
        "modo": "a pie" if a_pie else "vehículo",
        "cumple_limite_30min": bool(a_pie and minutos <= LIMITE_PIE_MIN),
        "recomendaciones": [],
    }
    if aviso_zona:
        res["recomendaciones"].append(aviso_zona)
    if sin_cupo:
        res["recomendaciones"].append(
            f"Puntos más cercanos SIN cupo (se omiten): {', '.join(sin_cupo)}.")
    if a_pie and minutos > LIMITE_PIE_MIN:
        res["recomendaciones"].append(
            f"A pie tomaría ~{minutos:.0f} min y el protocolo exige completar la "
            f"evacuación en menos de {LIMITE_PIE_MIN:.0f} min: solicita vehículo de brigada.")
    if movilidad_reducida and dist_km > UMBRAL_VEHICULO_KM:
        res["recomendaciones"].append(
            f"El punto está a más de {UMBRAL_VEHICULO_KM:.0f} km y hay movilidad "
            "reducida: el protocolo (sección 6) indica evacuar en vehículo de brigada.")
    res["recomendaciones"].append(
        "No cruces ríos, puentes ni quebradas; aléjate de los cauces (regla principal).")
    if con_geometria:
        res["_ruta_nodos"] = ruta
        res["_grafo"] = modo
    return res


# ----------------------------------------------------------------------
# PROBLEMA 2 — Ruta de recogida de la brigada (TSP con capacidad)
# ----------------------------------------------------------------------
def ruta_brigada(personas: list, vehiculo: str = "camioneta doble cabina",
                 con_geometria: bool = False) -> dict:
    """Plan de recogida de la brigada desde el Parque La Armenia.

    personas: [{"nombre","lat","lon","condicion"}, ...] (o "lugar" en vez de
    lat/lon). Hace varios viajes si no caben: primero sillas de ruedas,
    luego quienes estén más cerca del cauce (distancia a la zona de amenaza).
    Cada viaje termina en el punto seguro con cupo más cercano a la última
    recogida y el vehículo regresa a la base.
    """
    vehiculo = _normalizar(vehiculo)
    capacidad = None
    for nombre_v, puestos in VEHICULOS.items():
        if _normalizar(nombre_v) in vehiculo or vehiculo in _normalizar(nombre_v):
            capacidad, vehiculo = puestos, nombre_v
            break
    if capacidad is None:
        return {"error": f"Vehículo desconocido: '{vehiculo}'. "
                         f"Opciones: {list(VEHICULOS)}."}

    G = cargar_grafo_seguro("drive")
    _, _, poligono = cargar_zonas()
    base_lat, base_lon = LUGARES_CONOCIDOS["parque la armenia"]
    nodo_base, _ = _nodo_cercano(G, base_lat, base_lon)

    # Solo tienen sentido los nodos ALCANZABLES desde la base por calles
    # seguras: al podar la zona de amenaza quedan islas desconectadas.
    alcanzables = set(nx.single_source_dijkstra_path_length(G, nodo_base,
                                                            weight="length"))
    G_alcanzable = G.subgraph(alcanzables)

    pendientes = []
    for p in personas:
        q = dict(p)
        if ("lat" not in q or q.get("lat") is None) and q.get("lugar"):
            coords = buscar_lugar(q["lugar"])
            if coords is None:
                return {"error": f"No ubico el punto de recogida de "
                                 f"{q.get('nombre','?')}: '{q['lugar']}'."}
            q["lat"], q["lon"] = coords
        q["lat"], q["lon"] = float(q["lat"]), float(q["lon"])
        q["silla"] = "silla" in _normalizar(str(q.get("condicion", "")))
        q["puestos"] = 2 if q["silla"] else 1
        q["cuantos"] = int(q.get("cuantos", 1))  # ej. "Familia Cando (3)"
        q["puestos_total"] = q["puestos"] if q["silla"] else q["cuantos"]
        # Punto de recogida = nodo alcanzable más cercano. Si la persona está
        # dentro de la zona o en una calle aislada, la recogida se hace en el
        # borde seguro más cercano (y se avisa en el plan).
        q["nodo"], d_snap = _nodo_cercano(G_alcanzable, q["lat"], q["lon"])
        q["nota"] = None
        if en_zona_amenaza(q["lat"], q["lon"]):
            q["nota"] = (f"está DENTRO de la zona de amenaza: debe salir a pie y "
                         f"encontrarse con la brigada en el punto seguro de "
                         f"recogida (~{d_snap/1000:.1f} km).")
        elif d_snap > 250:
            q["nota"] = (f"su calle quedó aislada por la amenaza: recogida en el "
                         f"acceso seguro más cercano (~{d_snap/1000:.1f} km).")
        # distancia al cauce = distancia del punto al polígono de amenaza
        q["dist_cauce_m"] = Point(q["lon"], q["lat"]).distance(poligono) * 111_000
        pendientes.append(q)

    # Prioridad del plan (sección 4): sillas primero, luego cercanía al cauce
    pendientes.sort(key=lambda q: (not q["silla"], q["dist_cauce_m"]))

    viajes, geometria = [], []
    n_viaje = 0
    while pendientes:
        n_viaje += 1
        a_bordo, puestos_libres = [], capacidad
        # llenar el viaje respetando la prioridad
        for q in list(pendientes):
            if q["puestos_total"] <= puestos_libres:
                a_bordo.append(q)
                puestos_libres -= q["puestos_total"]
                pendientes.remove(q)
        if not a_bordo:
            return {"error": f"La persona {pendientes[0]['nombre']} no cabe en el "
                             f"vehículo '{vehiculo}' (revisa la capacidad)."}

        # Orden de recogida: vecino más cercano por el grafo seguro (TSP greedy)
        orden, actual = [], nodo_base
        restantes = list(a_bordo)
        minutos, km = 0.0, 0.0
        nodos_tramo = [nodo_base]
        while restantes:
            dist_map = nx.single_source_dijkstra_path_length(G, actual, weight="length")
            restantes.sort(key=lambda q: dist_map.get(q["nodo"], float("inf")))
            siguiente = restantes.pop(0)
            if dist_map.get(siguiente["nodo"], float("inf")) == float("inf"):
                return {"error": f"No hay ruta segura hasta {siguiente['nombre']}."}
            tramo = nx.shortest_path(G, actual, siguiente["nodo"], weight="length")
            km += _longitud_km(G, tramo)
            minutos += _minutos_vehiculo(G, tramo)
            minutos += MIN_ABORDAJE_SILLA if siguiente["silla"] else MIN_ABORDAJE
            orden.append(siguiente)
            nodos_tramo += tramo[1:]
            actual = siguiente["nodo"]

        # Destino: punto seguro con cupo más cercano a la última recogida
        personas_viaje = sum(q["cuantos"] for q in orden)
        puestos_viaje = sum(q["puestos_total"] for q in orden)
        dist_map = nx.single_source_dijkstra_path_length(G, actual, weight="length")
        mejor = None
        for p in cargar_puntos_seguros():
            nodo_p, d_acceso = _nodo_cercano(G, p["lat"], p["lon"])
            if d_acceso > 1200 or nodo_p not in dist_map:
                continue
            if cupo_disponible(p) < puestos_viaje:
                continue
            if mejor is None or dist_map[nodo_p] < mejor[0]:
                mejor = (dist_map[nodo_p], nodo_p, p)
        if mejor is None:
            return {"error": "Ningún punto seguro alcanzable tiene cupo para este viaje."}
        d_dest, nodo_dest, punto = mejor
        tramo = nx.shortest_path(G, actual, nodo_dest, weight="length")
        km += _longitud_km(G, tramo)
        minutos += _minutos_vehiculo(G, tramo)
        nodos_tramo += tramo[1:]

        # regreso a la base (plan, sección 3)
        tramo_regreso = nx.shortest_path(G, nodo_dest, nodo_base, weight="length")
        min_regreso = _minutos_vehiculo(G, tramo_regreso)

        viajes.append({
            "viaje": n_viaje,
            "orden_recogida": [
                {k: v for k, v in (
                    ("nombre", q["nombre"]),
                    ("condicion", q.get("condicion", "ninguna")),
                    ("personas", q["cuantos"]),
                    ("nota", q["nota"])) if v is not None} for q in orden],
            "ocupacion": f"{capacidad - puestos_libres}/{capacidad} puestos "
                         f"({personas_viaje} personas)",
            "destino": punto["nombre"],
            "destino_id": punto["id"],
            "distancia_km": round(km, 2),
            "minutos_ida": round(minutos, 1),
            "minutos_regreso_base": round(min_regreso, 1),
        })
        if con_geometria:
            geometria.append(nodos_tramo)

    total_personas = sum(sum(o["personas"] for o in v["orden_recogida"]) for v in viajes)
    res = {
        "vehiculo": vehiculo,
        "base": "Parque La Armenia (PS-28)",
        "total_personas": total_personas,
        "viajes_necesarios": len(viajes),
        "viajes": viajes,
        "nota": "Prioridad del plan: sillas de ruedas primero y luego quienes "
                "están más cerca del cauce. Una silla ocupa 2 puestos.",
    }
    if con_geometria:
        res["_geometria"] = geometria
    return res


# ----------------------------------------------------------------------
# Comparación obligatoria + mapas folium
# ----------------------------------------------------------------------
def _coords_de_ruta(G, ruta):
    return [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in ruta]


def mapa_comparacion(origen: dict, salida_html: str = "salidas/mapa_comparacion.html"):
    """Mapa folium: ruta sobre el grafo COMPLETO (cruza la zona) vs. ruta sobre
    el grafo SEGURO (la evita), con las zonas de amenaza sombreadas."""
    if "lugar" in origen and origen.get("lat") is None:
        lat, lon = buscar_lugar(origen["lugar"])
    else:
        lat, lon = float(origen["lat"]), float(origen["lon"])

    res = ruta_evacuacion({"lat": lat, "lon": lon}, a_pie=True, con_geometria=True)
    if "error" in res:
        raise RuntimeError(res["error"])
    G_seguro = cargar_grafo_seguro("walk")
    ruta_segura = res.pop("_ruta_nodos")

    # misma pareja origen→destino sobre el grafo completo
    G_full = cargar_grafo("walk")
    punto = next(p for p in cargar_puntos_seguros() if p["id"] == res["destino_id"])
    nodo_o, _ = _nodo_cercano(G_full, lat, lon)
    nodo_d, _ = _nodo_cercano(G_full, punto["lat"], punto["lon"])
    ruta_directa = nx.shortest_path(G_full, nodo_o, nodo_d, weight="length")
    km_directa = _longitud_km(G_full, ruta_directa)

    _, zonas_escenario, poligono = cargar_zonas()
    cruza = any(poligono.intersects(
        Point(G_full.nodes[n]["x"], G_full.nodes[n]["y"]))
        for n in ruta_directa)

    m = folium.Map(location=[lat, lon], zoom_start=14, tiles="OpenStreetMap")
    folium.GeoJson(
        zonas_escenario.to_json(),
        name=f"Zona de amenaza ({VOLCAN_ESCENARIO})",
        style_function=lambda f: {"fillColor": "#d73027", "color": "#a50026",
                                  "weight": 1, "fillOpacity": 0.35},
    ).add_to(m)
    folium.PolyLine(_coords_de_ruta(G_full, ruta_directa), color="#f03b20",
                    weight=4, dash_array="8",
                    tooltip=f"Ruta directa ({km_directa:.2f} km) — "
                            f"{'CRUZA la zona' if cruza else 'no cruza'}").add_to(m)
    folium.PolyLine(_coords_de_ruta(G_seguro, ruta_segura), color="#1a9641",
                    weight=5,
                    tooltip=f"Ruta segura ({res['distancia_km']} km, "
                            f"{res['minutos']} min)").add_to(m)
    folium.Marker([lat, lon], tooltip="Origen",
                  icon=folium.Icon(color="blue", icon="user")).add_to(m)
    folium.Marker([punto["lat"], punto["lon"]],
                  tooltip=f"{punto['nombre']} (cupo {cupo_disponible(punto)})",
                  icon=folium.Icon(color="green", icon="flag")).add_to(m)
    folium.LayerControl().add_to(m)

    salida = RAIZ / salida_html
    salida.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(salida))
    return {"mapa": str(salida), "ruta_directa_km": round(km_directa, 2),
            "ruta_directa_cruza_zona": bool(cruza), "ruta_segura": res, "folium": m}


def mapa_brigada(plan: dict, personas: list,
                 salida_html: str = "salidas/mapa_brigada.html"):
    """Dibuja los viajes de la brigada (requiere plan con _geometria)."""
    G = cargar_grafo_seguro("drive")
    _, zonas_escenario, _ = cargar_zonas()
    base = LUGARES_CONOCIDOS["parque la armenia"]
    m = folium.Map(location=base, zoom_start=13, tiles="OpenStreetMap")
    folium.GeoJson(zonas_escenario.to_json(),
                   style_function=lambda f: {"fillColor": "#d73027",
                                             "color": "#a50026",
                                             "weight": 1, "fillOpacity": 0.35}).add_to(m)
    colores = ["#1f78b4", "#33a02c", "#6a3d9a", "#ff7f00"]
    for i, nodos in enumerate(plan.get("_geometria", [])):
        folium.PolyLine(_coords_de_ruta(G, nodos), color=colores[i % 4], weight=5,
                        tooltip=f"Viaje {i+1}").add_to(m)
    folium.Marker(base, tooltip="Base: Parque La Armenia",
                  icon=folium.Icon(color="darkblue", icon="home")).add_to(m)
    for p in personas:
        coords = (p.get("lat"), p.get("lon"))
        if coords[0] is None and p.get("lugar"):
            coords = buscar_lugar(p["lugar"])
        if coords and coords[0] is not None:
            folium.Marker(coords, tooltip=f"{p['nombre']} ({p.get('condicion','')})",
                          icon=folium.Icon(color="orange", icon="user")).add_to(m)
    salida = RAIZ / salida_html
    salida.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(salida))
    return str(salida)
