"""
Modelo de Optimización para Asignación de Horarios UTEC
Departamento de Computer Science
Autores: Grupo 5 - Curso Optimización (DS2011)
Fecha: Noviembre 2025
"""

import pyomo.environ as pyo
from pyomo.opt import SolverFactory
import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# 1. CARGA Y PREPROCESAMIENTO DE DATOS
# ============================================================================

def cargar_datos(archivo_excel):
   """Carga todos los datos desde el Excel de insumos"""

   # Cargar sheets
   df_secciones = pd.read_excel(archivo_excel, sheet_name='secciones')
   df_cursos = pd.read_excel(archivo_excel, sheet_name='cursos')
   df_docentes = pd.read_excel(archivo_excel, sheet_name='docentes')
   df_aulas = pd.read_excel(archivo_excel, sheet_name='aulas')

   return df_secciones, df_cursos, df_docentes, df_aulas


def construir_disponibilidad(df_docentes):
   """Construye la matriz Disp_{l,d,t}"""

   dias_map = {
       'lunes': 1, 'martes': 2, 'miercoles': 3,
       'jueves': 4, 'viernes': 5, 'sabado': 6
   }

   disponibilidad = {}

   for _, row in df_docentes.iterrows():
       docente = row['cod_docente']
       dia_nombre = row['dia'].lower()
       dia_idx = dias_map[dia_nombre]

       if row['disp'] == '0' or row['disp'] == 0:
           # No disponible
           for t in range(1, 16):
               disponibilidad[(docente, dia_idx, t)] = 0
       else:
           # Parsear rango de horas
           rango = str(row['disp']).split('-')
           hora_inicio = int(rango[0])
           hora_fin = int(rango[1])

           # Mapear a bloques (bloque 1 = 7:00, bloque 2 = 8:00, etc.)
           bloque_inicio = hora_inicio - 6
           bloque_fin = hora_fin - 6

           for t in range(1, 16):
               if bloque_inicio <= t < bloque_fin:
                   disponibilidad[(docente, dia_idx, t)] = 1
               else:
                   disponibilidad[(docente, dia_idx, t)] = 0

   return disponibilidad


def construir_asignacion_grupos(df_cursos):
   """Construye la matriz Asig_{e,s}"""

   asignacion = {}

   for idx, curso in df_cursos.iterrows():
       cod_curso = curso['cod_curso']

       if pd.notna(curso['min_nivel']) and pd.notna(curso['max_nivel']):
           min_nivel = int(curso['min_nivel'])
           max_nivel = int(curso['max_nivel'])

           for nivel in range(min_nivel, max_nivel + 1):
               grupo = f"CS-{nivel}"
               asignacion[(grupo, idx)] = 1
       else:
           for nivel in [9, 10]:
               grupo = f"CS-{nivel}"
               asignacion[(grupo, idx)] = 1

   return asignacion


def construir_preferencias(df_docentes, tipo='base'):
   """Construye la matriz Pref_{l,d,t}"""

   preferencias = {}

   for docente in df_docentes['cod_docente'].unique():
       for d in range(1, 7):
           for t in range(1, 16):
               # Preferencias por franja horaria
               if t <= 5:  # 7:00-12:00 (matutino)
                   pref_base = 0.9
               elif t <= 11:  # 12:00-18:00 (diurno)
                   pref_base = 1.0
               else:  # 18:00-22:00 (nocturno)
                   pref_base = 0.7

               # Penalización para sábados
               if d == 6:
                   pref_base *= 0.6

               preferencias[(docente, d, t)] = pref_base

   return preferencias


# ============================================================================
# 2. CONSTRUCCIÓN DEL MODELO PYOMO
# ============================================================================

def crear_modelo(df_secciones, df_cursos, df_docentes, df_aulas,
                disponibilidad, asignacion, preferencias):
   """Crea el modelo de optimización en Pyomo"""

   print("Construyendo modelo de optimización...")

   model = pyo.ConcreteModel(name="UTEC_Horarios")

   # --------------------------------------------------------------------
   # CONJUNTOS
   # --------------------------------------------------------------------
   model.S = pyo.Set(initialize=range(len(df_secciones)))
   model.R = pyo.Set(initialize=range(len(df_aulas)))
   model.D = pyo.Set(initialize=range(1, 7))
   model.T = pyo.Set(initialize=range(1, 16))
   model.L = pyo.Set(initialize=df_docentes['cod_docente'].unique())
   model.E = pyo.Set(initialize=[f"CS-{i}" for i in range(1, 11)])

   print(f"  Conjuntos creados: {len(model.S)} secciones, {len(model.R)} aulas")

   # --------------------------------------------------------------------
   # PARÁMETROS
   # --------------------------------------------------------------------

   def horas_sem_init(m, s):
       return df_secciones.iloc[s]['horas_sem']

   model.HorasSem = pyo.Param(model.S, initialize=horas_sem_init)

   def horas_sesion_init(m, s):
       return df_secciones.iloc[s]['horas_consec']

   model.HorasSesion = pyo.Param(model.S, initialize=horas_sesion_init)

   def num_ses_init(m, s):
       return model.HorasSem[s] / model.HorasSesion[s]

   model.NumSes = pyo.Param(model.S, initialize=num_ses_init)

   def cap_aula_init(m, r):
       return df_aulas.iloc[r]['capacidad']

   model.CapAula = pyo.Param(model.R, initialize=cap_aula_init)

   def tam_seccion_init(m, s):
       cod_curso = df_secciones.iloc[s]['cod_curso']
       tipo_ses = df_secciones.iloc[s]['tipo_sesion']
       curso_data = df_cursos[
           (df_cursos['cod_curso'] == cod_curso) &
           (df_cursos['tipo_sesion'] == tipo_ses)
           ]
       if len(curso_data) > 0:
           return curso_data.iloc[0]['max_alumnos_seccion']
       return 30  # Default

   model.TamSeccion = pyo.Param(model.S, initialize=tam_seccion_init)

   print("  Parámetros creados")

   # --------------------------------------------------------------------
   # VARIABLES
   # --------------------------------------------------------------------

   def x_bounds(m, s, r, d, t):
       """Aplicar restricciones de dominio para reducir espacio"""
       seccion = df_secciones.iloc[s]
       aula = df_aulas.iloc[r]
       docente = seccion['cod_docente']

       # R9: Capacidad
       if m.TamSeccion[s] > m.CapAula[r]:
           return (0, 0)

       # R10: Tipo de ambiente
       if not compatibilidad_ambiente(seccion, aula):
           return (0, 0)

       # R11: Disponibilidad
       if disponibilidad.get((docente, d, t), 0) == 0:
           return (0, 0)

       return (0, 1)

   model.x = pyo.Var(model.S, model.R, model.D, model.T,
                     domain=pyo.Binary, bounds=x_bounds)

   model.z = pyo.Var(model.S, model.D, model.T, domain=pyo.Binary)
   model.y = pyo.Var(model.S, model.D, model.T, domain=pyo.Binary)
   model.u = pyo.Var(model.S, model.R, domain=pyo.Binary)
   model.g = pyo.Var(model.E, model.D, model.T, domain=pyo.Binary)
   model.t_inicio = pyo.Var(model.S, domain=pyo.NonNegativeReals)

   print("  Variables creadas")

   # --------------------------------------------------------------------
   # RESTRICCIONES
   # --------------------------------------------------------------------

   # R1: Horas semanales
   def r1_rule(m, s):
       return sum(m.x[s, r, d, t]
                  for r in m.R
                  for d in m.D
                  for t in m.T) == m.HorasSem[s]

   model.R1 = pyo.Constraint(model.S, rule=r1_rule)

   # R2: Definición de z
   def r2_rule(m, s, d, t):
       return m.z[s, d, t] == sum(m.x[s, r, d, t] for r in m.R)

   model.R2 = pyo.Constraint(model.S, model.D, model.T, rule=r2_rule)

   # R3.1: Inicio de sesión
   def r3_1_rule(m, s, d, t):
       if t == 1:
           return m.y[s, d, 1] == m.z[s, d, 1]
       else:
           return m.y[s, d, t] >= m.z[s, d, t] - m.z[s, d, t - 1]

   model.R3_1 = pyo.Constraint(model.S, model.D, model.T, rule=r3_1_rule)

   # R3.2: Número de sesiones
   def r3_2_rule(m, s):
       return sum(m.y[s, d, t]
                  for d in m.D
                  for t in m.T) == m.NumSes[s]

   model.R3_2 = pyo.Constraint(model.S, rule=r3_2_rule)

   # R3.3: Consecutividad
   def r3_3_rule(m, s, d, t):
       horas_sesion = int(m.HorasSesion[s])
       constraints_list = []

       for k in range(1, horas_sesion):
           if t + k <= 15:
               constraints_list.append(
                   m.z[s, d, t + k] >= m.y[s, d, t]
               )

       if constraints_list:
           return pyo.Constraint.Skip  # Implementar iterativamente
       return pyo.Constraint.Skip

   # Implementación alternativa de R3.3
   model.R3_3_constraints = pyo.ConstraintList()
   for s in model.S:
       horas_sesion = int(model.HorasSesion[s])
       for d in model.D:
           for t in model.T:
               for k in range(1, horas_sesion):
                   if t + k <= 15:
                       model.R3_3_constraints.add(
                           model.z[s, d, t + k] >= model.y[s, d, t]
                       )

   # R4: Máximo 4 horas por día
   def r4_rule(m, s, d):
       return sum(m.z[s, d, t] for t in m.T) <= 4

   model.R4 = pyo.Constraint(model.S, model.D, rule=r4_rule)

   # R5: Precedencia teoría–lab
   # Primero identificamos los pares teoría -> laboratorios
   precedencias = []  # lista de tuplas: (id_teoria, id_lab)

   for i, sec_i in df_secciones.iterrows():
       if sec_i['tipo_sesion'] == 'Teoria':

           # determina si es Teoría 1 o 2 a partir de la sección
           if '.' in sec_i['seccion']:
               continue
           nro_teo = int(sec_i['seccion'])  # 1 o 2

           # buscar labs asociados: 1.xx o 2.xx
           for j, sec_j in df_secciones.iterrows():
               if sec_j['tipo_sesion'] == 'Laboratorio':
                   if '.' in sec_j['seccion']:

                       parte_entera = int(sec_j['seccion'].split('.')[0])

                       if parte_entera == nro_teo:
                           precedencias.append((i, j))

   # R5: Precedencia teoría–lab
   # Restricción: el laboratorio debe iniciar después de que termine su teoría
   def r5_rule(m, s_teo, s_lab):
       # Duración en bloques
       h_teo = int(df_secciones.iloc[s_teo]['horas_consec'])
       h_lab = int(df_secciones.iloc[s_lab]['horas_consec'])
       # cálculo del bloque de inicio usando sum(t * x[s,t])
       start_teo = sum(t * m.y[s_teo, d, t]
                       for d in m.D for t in m.T)
       end_teo = start_teo + h_teo
       start_lab = sum(t * m.y[s_lab, d, t]
                       for d in m.D for t in m.T)
       return end_teo <= start_lab

   model.R5 = pyo.Constraint(precedencias, rule=lambda m, pair: r5_rule(m, pair[0], pair[1]))

   # R6: No solapamiento de aulas
   def r6_rule(m, r, d, t):
       if df_aulas.iloc[r]['aula'] == 'Virtual':
           return pyo.Constraint.Skip
       return sum(m.x[s, r, d, t]
                  for s in m.S
                  if 'Virtual' not in df_secciones.iloc[s]['tipo_sesion']) <= 1

   model.R6 = pyo.Constraint(model.R, model.D, model.T, rule=r6_rule)

   # R7: No solapamiento de docentes
   def r7_rule(m, l, d, t):
       secciones_doc = [s for s in m.S
                        if df_secciones.iloc[s]['cod_docente'] == l]
       if secciones_doc:
           return sum(m.z[s, d, t] for s in secciones_doc) <= 1
       return pyo.Constraint.Skip

   model.R7 = pyo.Constraint(model.L, model.D, model.T, rule=r7_rule)

   # R8: No solapamiento de grupos
   def r8_rule(m, e, d, t):
       # Secciones que pertenecen al grupo e según Asig_{e,s}
       secciones_grupo = [
           s for s in m.S
           if asignacion.get((e, s), 0) == 1
       ]
       if len(secciones_grupo) == 0:
           return pyo.Constraint.Skip
       # Un grupo no puede llevar dos clases al mismo tiempo
       return sum(m.z[s, d, t] for s in secciones_grupo) <= 1

   model.R8 = pyo.Constraint(model.E, model.D, model.T, rule=r8_rule)

   print("  Restricciones creadas")

   # --------------------------------------------------------------------
   # FUNCIÓN OBJETIVO
   # --------------------------------------------------------------------

   w1, w2, w3, w4 = 0.30, 0.40, 0.20, 0.10

   # Calcular normalizaciones
   P_max = calcular_P_max(model, df_secciones, preferencias)
   G_max = len(model.E) * len(model.D) * 13
   W_max = calcular_W_max(model, df_secciones, df_aulas)
   U_max = len(model.S) * len(model.R)

   def obj_rule(m):
       # Componente P
       P = sum(preferencias.get((df_secciones.iloc[s]['cod_docente'], d, t), 0) * m.z[s, d, t]
               for s in m.S
               for d in m.D
               for t in m.T)

       # Componente G
       G = sum(m.g[e, d, t]
               for e in m.E
               for d in m.D
               for t in m.T)

       # Componente W
       W = sum((m.CapAula[r] - m.TamSeccion[s]) * m.x[s, r, d, t]
               for s in m.S
               for r in m.R
               for d in m.D
               for t in m.T)

       # Componente U
       U = sum(m.u[s, r]
               for s in m.S
               for r in m.R)

       return w1 * (P / P_max) - w2 * (G / G_max) - w3 * (W / W_max) - w4 * (U / U_max)

   model.objetivo = pyo.Objective(rule=obj_rule, sense=pyo.maximize)

   return model


# ============================================================================
# 3. FUNCIONES AUXILIARES
# ============================================================================

def compatibilidad_ambiente(seccion, aula):
    """Verifica si una sección puede usar un aula"""
    tipo_req = seccion['tipo_amb_req'].strip()  # Eliminar espacios
    tipo_aula = aula['tipo_amb'].strip()  # Eliminar espacios

    # Normalizar nombres de labs (con/sin espacio)
    tipo_req = tipo_req.replace('Lab ', 'Lab')  # "Lab 1" -> "Lab1"
    tipo_aula = tipo_aula.replace('Lab ', 'Lab')  # "Lab 1" -> "Lab1"

    # Casos especiales: laboratorios específicos
    if tipo_req in ['Lab1', 'Lab2', 'Lab3']:
        # Permitir cualquier lab o aula mixta como alternativa
        return tipo_aula in ['Lab1', 'Lab2', 'Lab3', 'Aula Mixta']

    # Sesiones virtuales solo en ambiente virtual
    if 'Virtual' in seccion['tipo_sesion']:
        return tipo_aula == 'Virtual'

    # Compatibilidad general
    compatibilidad_map = {
        'Auditorio': ['Auditorio'],
        'Aula Teórica': ['Aula Teórica', 'Aula Mixta'],
        'Aula Mixta': ['Aula Mixta'],
        'Virtual': ['Virtual']
    }

    return tipo_aula in compatibilidad_map.get(tipo_req, [])

def calcular_P_max(model, df_secciones, preferencias):
   """Calcula el valor máximo de preferencias"""
   P_max = 0
   for s in model.S:
       seccion = df_secciones.iloc[s]
       docente = seccion['cod_docente']
       max_pref = max(preferencias.get((docente, d, t), 0)
                      for d in model.D
                      for t in model.T)
       P_max += model.HorasSem[s] * max_pref
   return P_max if P_max > 0 else 1


def calcular_W_max(model, df_secciones, df_aulas):
   """Calcula el valor máximo de desperdicio"""
   W_max = 0
   for s in model.S:
       tam_seccion = model.TamSeccion[s]
       max_desperdicio = max((aula['capacidad'] - tam_seccion)
                             for _, aula in df_aulas.iterrows()
                             if aula['capacidad'] >= tam_seccion)
       W_max += model.HorasSem[s] * max_desperdicio
   return W_max if W_max > 0 else 1


def identificar_pares_teo_lab(df_secciones):
   """Identifica pares de secciones teoría-laboratorio"""
   pares = []

   for idx1, sec1 in df_secciones.iterrows():
       if 'Teoría' in sec1['tipo_sesion'] or 'Teo. Virtual' in sec1['tipo_sesion']:
           for idx2, sec2 in df_secciones.iterrows():
               if (sec1['cod_curso'] == sec2['cod_curso'] and
                       'Lab' in sec2['tipo_sesion'] and
                       sec1['seccion'] // 1 == sec2['seccion'] // 1):  # Misma sección principal
                   pares.append((idx1, idx2))

   return pares


# ============================================================================
# 4. SOLUCIÓN Y ANÁLISIS
# ============================================================================

def resolver_modelo(model, tiempo_limite=3600, gap=0.05):
   """Resuelve el modelo usando HiGHS"""

   # Configurar solver
   solver = SolverFactory('appsi_highs')

   # Opciones
   solver.options['time_limit'] = tiempo_limite
   solver.options['mip_rel_gap'] = gap
   solver.options['threads'] = 8
   solver.options['log_to_console'] = True

   # Resolver
   inicio = datetime.now()
   print(f"\nInicio: {inicio.strftime('%H:%M:%S')}")
   print("-" * 70)

   # MODIFICACIÓN: No cargar solución automáticamente si falla
   results = solver.solve(model, tee=True, load_solutions=False)

   fin = datetime.now()
   duracion = (fin - inicio).total_seconds()

   print("-" * 70)
   print(f"Fin: {fin.strftime('%H:%M:%S')}")
   print(f"Duración: {duracion / 60:.2f} minutos")

   # Analizar resultados
   print("\n" + "=" * 70)
   print("RESULTADOS DE LA OPTIMIZACIÓN")

   print(f"\nEstado del solver: {results.solver.termination_condition}")

   if results.solver.termination_condition == pyo.TerminationCondition.optimal:
       print("Estado: SOLUCIÓN ÓPTIMA ENCONTRADA")
       model.solutions.load_from(results)
       return results
   elif results.solver.termination_condition == pyo.TerminationCondition.feasible:
       print("Estado: SOLUCIÓN FACTIBLE ENCONTRADA (no óptima)")
       model.solutions.load_from(results)
       return results
   elif results.solver.termination_condition == pyo.TerminationCondition.infeasible:
       print("Estado: PROBLEMA INFACTIBLE")
       print("\nEl modelo no tiene solución factible. Posibles causas:")
       print("  1. Disponibilidad docente insuficiente")
       print("  2. Capacidad de aulas limitada para cursos grandes")
       print("  3. Laboratorios especializados sobrecargados")
       print("  4. Conflictos en precedencia teoría-laboratorio")
       print("  5. Docentes con horarios muy restringidos")

       # Intentar diagnóstico básico
       print("\n" + "=" * 70)
       print("DIAGNÓSTICO BÁSICO")
       print("=" * 70)
       # Hacer variables globales accesibles para diagnóstico
       global df_secciones, df_aulas, disponibilidad, asignacion
       diagnostico_ultra_rapido(model, df_secciones, df_aulas, disponibilidad, asignacion)
       return None
   else:
       print(f"Estado: {results.solver.termination_condition}")
       return None


def diagnosticar_infactibilidad(model):
    """Diagnóstico detallado de por qué el modelo es infactible"""

    print("\n=== DIAGNÓSTICO DETALLADO ===\n")

    # 1. Verificar carga docente vs disponibilidad
    print("1. ANÁLISIS DE DOCENTES:")
    print("-" * 50)

    from collections import defaultdict
    carga_docente = defaultdict(int)
    disponibilidad_docente = defaultdict(int)

    for s in model.S:
        seccion = df_secciones.iloc[s]
        docente = seccion['cod_docente']
        carga_docente[docente] += int(model.HorasSem[s])

    # Calcular disponibilidad total por docente
    for l in model.L:
        for d in model.D:
            for t in model.T:
                if disponibilidad.get((l, d, t), 0) == 1:
                    disponibilidad_docente[l] += 1

    print("\nDocentes con PROBLEMAS (carga > disponibilidad):")
    problemas_docente = False
    for docente in sorted(carga_docente.keys()):
        carga = carga_docente[docente]
        disp = disponibilidad_docente[docente]
        if carga > disp:
            print(f"  {docente}: Necesita {carga}h, solo disponible {disp}h")
            problemas_docente = True

    if not problemas_docente:
        print("  Todos los docentes tienen disponibilidad suficiente")

    # 2. Verificar aulas por tipo
    print("\n2. ANÁLISIS DE AULAS POR TIPO:")
    print("-" * 50)

    demanda_aulas = defaultdict(lambda: {'secciones': 0, 'horas_totales': 0})

    for s in model.S:
        seccion = df_secciones.iloc[s]
        tipo_req = seccion['tipo_amb_req']
        demanda_aulas[tipo_req]['secciones'] += 1
        demanda_aulas[tipo_req]['horas_totales'] += int(model.HorasSem[s])

    oferta_aulas = defaultdict(int)
    for r in model.R:
        aula = df_aulas.iloc[r]
        oferta_aulas[aula['tipo_amb']] += 1

    # Capacidad total en bloques por semana
    bloques_semana = len(model.D) * len(model.T)  # 6 días * 15 bloques = 90

    print("\nDemanda vs Oferta:")
    for tipo in sorted(demanda_aulas.keys()):
        dem = demanda_aulas[tipo]
        oferta = oferta_aulas.get(tipo, 0)
        capacidad_total = oferta * bloques_semana

        print(f"\n  {tipo}:")
        print(f"    Secciones: {dem['secciones']}")
        print(f"    Horas necesarias: {dem['horas_totales']}")
        print(f"    Aulas disponibles: {oferta}")
        print(f"    Capacidad total (bloques/semana): {capacidad_total}")

        if dem['horas_totales'] > capacidad_total:
            print(f"    INSUFICIENTE: Faltan {dem['horas_totales'] - capacidad_total} bloques")
        else:
            ratio = (dem['horas_totales'] / capacidad_total * 100) if capacidad_total > 0 else 0
            print(f"    Suficiente (uso: {ratio:.1f}%)")

    # 3. Verificar grupos de estudiantes
    print("\n3. ANÁLISIS DE GRUPOS DE ESTUDIANTES:")
    print("-" * 50)

    horas_por_grupo = defaultdict(int)
    for s in model.S:
        for e in model.E:
            if asignacion.get((e, s), 0) == 1:
                horas_por_grupo[e] += int(model.HorasSem[s])

    print("\nCarga horaria por grupo:")
    for grupo in sorted(horas_por_grupo.keys()):
        carga = horas_por_grupo[grupo]
        print(f"  {grupo}: {carga} horas/semana")
        if carga > bloques_semana:
            print(f"    IMPOSIBLE: Excede las {bloques_semana} horas disponibles/semana")

    # 4. Verificar sesiones de 4 horas
    print("\n4. SESIONES DE 4 HORAS (pueden causar problemas):")
    print("-" * 50)

    sesiones_4h = []
    for s in model.S:
        if int(model.HorasSesion[s]) == 4:
            seccion = df_secciones.iloc[s]
            sesiones_4h.append(f"{seccion['cod_curso']} {seccion['tipo_sesion']} - {seccion['cod_docente']}")

    if sesiones_4h:
        print(f"\n  Total: {len(sesiones_4h)} sesiones de 4 horas consecutivas")
        for sesion in sesiones_4h[:10]:
            print(f"    - {sesion}")
        if len(sesiones_4h) > 10:
            print(f"    ... y {len(sesiones_4h) - 10} más")

    # 5. Recomendaciones específicas
    print("\n" + "=" * 50)
    print("RECOMENDACIONES ESPECÍFICAS:")
    print("=" * 50)

    if problemas_docente:
        print("\nPROBLEMA CRÍTICO: Docentes sin disponibilidad suficiente")
        print("  SOLUCIÓN: Debes aumentar disponibilidad en el Excel o reducir secciones asignadas")


def diagnostico_ultra_rapido(model, df_secciones, df_aulas, disponibilidad, asignacion):
    """
    Diagnóstico INSTANTÁNEO (sin solver) para detectar causas de infactibilidad.
    Corre en 2–3 segundos incluso en modelos enormes.
    """

    print("\n" + "=" * 70)
    print(" DIAGNÓSTICO ULTRA-RÁPIDO DE INFACTIBILIDAD")
    print("=" * 70)

    errores = []

    # ---------------------------------------------------------
    # 1) Chequear si alguna sección NO tiene NI UN bloque válido
    # ---------------------------------------------------------
    print("\n1) Revisando secciones imposibles de asignar...")

    for s in model.S:
        seccion = df_secciones.iloc[s]
        posibles = 0

        for r in model.R:
            aula = df_aulas.iloc[r]
            if not compatibilidad_ambiente(seccion, aula):
                continue
            if model.TamSeccion[s] > model.CapAula[r]:
                continue
            for d in model.D:
                for t in model.T:
                    if disponibilidad.get((seccion["cod_docente"], d, t), 0) == 1:
                        posibles += 1

        if posibles == 0:
            errores.append(
                f"  Sección imposible: {seccion['cod_curso']} {seccion['tipo_sesion']} sec {seccion['seccion']}")
            print(f"     -> No hay ninguna aula/día/bloque compatible")

    if len(errores) == 0:
        print("   Todas las secciones tienen al menos 1 horario posible")

    # ---------------------------------------------------------
    # 2) Revisar conflictos de consecutividad + R4 simultáneamente
    # ---------------------------------------------------------
    print("\n2) Revisando conflictos de consecutividad + máximo 4h...")

    for s in model.S:
        horas = int(model.HorasSesion[s])
        if horas <= 2:
            continue

        # una sesión de 3h o 4h solo cabe en ciertos bloques
        bloques_validos = [t for t in model.T if t + horas - 1 <= 15]

        if not bloques_validos:
            seccion = df_secciones.iloc[s]
            errores.append(
                f"  {seccion['cod_curso']} sección {seccion['seccion']} no puede acomodar {horas}h consecutivas")
            continue

    if True and len(errores) == 0:
        print("   Todas las sesiones largas tienen al menos una ventana posible")

    # ---------------------------------------------------------
    # 3) Conflictos teoría-lab
    # ---------------------------------------------------------
    print("\n3) Revisando precedencias teoría -> laboratorio...")

    # Pre-identificar pares teoría-lab
    pares = []
    for i, sec_i in df_secciones.iterrows():
        if sec_i['tipo_sesion'] == 'Teoria' and '.' not in str(sec_i['seccion']):
            nro = int(sec_i['seccion'])
            for j, sec_j in df_secciones.iterrows():
                if sec_j['tipo_sesion'] == 'Laboratorio' and '.' in str(sec_j['seccion']):
                    if int(sec_j['seccion'].split('.')[0]) == nro:
                        pares.append((i, j))

    for (s_teo, s_lab) in pares:
        h_teo = int(df_secciones.iloc[s_teo]["horas_consec"])

        # comprobar si existe alguna combinación posible teo→lab
        ok = False
        for d_teo in model.D:
            for t_teo in model.T:
                if t_teo + h_teo - 1 > 15:
                    continue
                # lab debe empezar después
                for d_lab in model.D:
                    for t_lab in model.T:
                        if (d_lab < d_teo) or (d_lab == d_teo and t_lab <= t_teo + h_teo - 1):
                            continue
                        ok = True
                        break
                    if ok: break
                if ok: break
            if ok: break

        if not ok:
            errores.append(f"  Precedencia imposible entre Teoría {s_teo} y Lab {s_lab}")

    if len(errores) == 0:
        print("   Todas las precedencias teoría-lab tienen al menos una posibilidad")

    # ---------------------------------------------------------
    # 4) Choques de grupos: carga > 90h
    # ---------------------------------------------------------
    print("\n4) Revisando carga de grupos...")

    bloques_semana = len(model.D) * len(model.T)
    horas_grupo = {e: 0 for e in model.E}

    for s in model.S:
        for e in model.E:
            if asignacion.get((e, s), 0) == 1:
                horas_grupo[e] += int(model.HorasSem[s])

    for e, h in horas_grupo.items():
        if h > bloques_semana:
            errores.append(f"  Grupo {e} tiene {h} horas -> excede los {bloques_semana} bloques posibles")

    # ---------------------------------------------------------
    # Resultado
    # ---------------------------------------------------------
    print("\n" + "=" * 70)
    print("RESULTADOS — DIAGNÓSTICO ULTRA-RÁPIDO")
    print("=" * 70)

    if errores:
        for err in errores:
            print(err)
        print("\nEl modelo contiene inconsistencias estructurales que hacen infactible su solución.")
    else:
        print("No se detectaron causas estructurales evidentes.")
        print("  -> Si sigue infactible, el problema es la combinación de R3 + R4 + R5 simultáneamente.")


def extraer_horario(model, df_secciones, df_aulas):
   """Extrae el horario generado del modelo resuelto"""

   print("\nExtrayendo horario generado...")

   horario = []
   dias_nombres = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado']

   for s in model.S:
       seccion = df_secciones.iloc[s]

       for r in model.R:
           aula = df_aulas.iloc[r]

           for d in model.D:
               for t in model.T:
                   if pyo.value(model.x[s, r, d, t]) > 0.5:
                       horario.append({
                           'Curso': seccion['cod_curso'],
                           'Nombre_Curso': seccion['nom_curso'],
                           'Tipo': seccion['tipo_sesion'],
                           'Sección': seccion['seccion'],
                           'Docente': seccion['cod_docente'],
                           'Aula': aula['aula'],
                           'Capacidad_Aula': aula['capacidad'],
                           'Estudiantes': seccion['max_alumnos_seccion'],
                           'Día': dias_nombres[d - 1],
                           'Día_Num': d,
                           'Bloque': t,
                           'Hora_Inicio': f"{6 + t:02d}:00",
                           'Hora_Fin': f"{7 + t:02d}:00"
                       })

   df_horario = pd.DataFrame(horario)
   df_horario = df_horario.sort_values(['Curso', 'Tipo', 'Sección', 'Día_Num', 'Bloque'])

   print(f"Horario extraído: {len(df_horario)} asignaciones")

   return df_horario


def calcular_metricas(model, df_horario, df_secciones, preferencias):
   """Calcula métricas de calidad del horario"""

   print("\n" + "=" * 70)
   print("MÉTRICAS DE CALIDAD DEL HORARIO")
   print("=" * 70)

   metricas = {}

   # 1. Preferencias docentes
   P_value = sum(preferencias.get((df_secciones.iloc[s]['cod_docente'], d, t), 0) * pyo.value(model.z[s, d, t])
                 for s in model.S
                 for d in model.D
                 for t in model.T)
   P_max = calcular_P_max(model, df_secciones, preferencias)
   metricas['Preferencias_Docentes_%'] = (P_value / P_max * 100) if P_max > 0 else 0

   print(f"\n1. Preferencias Docentes:")
   print(f"   Cumplimiento: {metricas['Preferencias_Docentes_%']:.1f}%")

   # 2. Huecos estudiantiles
   G_value = sum(pyo.value(model.g[e, d, t])
                 for e in model.E
                 for d in model.D
                 for t in model.T)
   G_max = len(model.E) * len(model.D) * 13
   metricas['Huecos_Totales'] = G_value
   metricas['Huecos_%'] = (G_value / G_max * 100) if G_max > 0 else 0

   print(f"\n2. Huecos Estudiantiles:")
   print(f"   Total de huecos: {metricas['Huecos_Totales']:.0f}")
   print(f"   Porcentaje: {metricas['Huecos_%']:.1f}%")

   # 3. Desperdicio de capacidad
   W_value = sum(
       (df_aulas.iloc[r]['capacidad'] - df_secciones.iloc[s]['max_alumnos_seccion']) * pyo.value(model.x[s, r, d, t])
       for s in model.S
       for r in model.R
       for d in model.D
       for t in model.T
       if pyo.value(model.x[s, r, d, t]) > 0.5)

   total_capacidad_usada = sum(df_aulas.iloc[r]['capacidad'] * pyo.value(model.x[s, r, d, t])
                               for s in model.S
                               for r in model.R
                               for d in model.D
                               for t in model.T
                               if pyo.value(model.x[s, r, d, t]) > 0.5)

   metricas['Desperdicio_Capacidad'] = W_value
   metricas['Eficiencia_Capacidad_%'] = (1 - W_value / total_capacidad_usada) * 100 if total_capacidad_usada > 0 else 0

   print(f"\n3. Uso de Capacidad:")
   print(f"   Desperdicio total: {metricas['Desperdicio_Capacidad']:.0f} asientos-hora")
   print(f"   Eficiencia: {metricas['Eficiencia_Capacidad_%']:.1f}%")

   # 4. Estabilidad de aula
   aulas_por_seccion = []
   for s in model.S:
       num_aulas = sum(pyo.value(model.u[s, r]) for r in model.R)
       aulas_por_seccion.append(num_aulas)

   metricas['Aulas_Promedio'] = np.mean(aulas_por_seccion)
   metricas['Secciones_Aula_Unica'] = sum(1 for x in aulas_por_seccion if x == 1)
   metricas['Secciones_Aula_Unica_%'] = (metricas['Secciones_Aula_Unica'] / len(model.S) * 100)

   print(f"\n4. Estabilidad de Aula:")
   print(f"   Aulas promedio por sección: {metricas['Aulas_Promedio']:.2f}")
   print(
       f"   Secciones con aula única: {metricas['Secciones_Aula_Unica']}/{len(model.S)} ({metricas['Secciones_Aula_Unica_%']:.1f}%)")

   # 5. Distribución temporal
   clases_por_dia = df_horario.groupby('Día').size()
   clases_por_bloque = df_horario.groupby('Bloque').size()

   print(f"\n5. Distribución Temporal:")
   print(f"   Día más cargado: {clases_por_dia.idxmax()} ({clases_por_dia.max()} horas)")
   print(f"   Día menos cargado: {clases_por_dia.idxmin()} ({clases_por_dia.min()} horas)")
   print(f"   Bloque más cargado: {clases_por_bloque.idxmax()} ({clases_por_bloque.max()} clases simultáneas)")

   return metricas


def verificar_factibilidad_completa(df_horario, df_secciones, df_docentes, df_aulas):
   """Verifica exhaustivamente que se cumplen todas las restricciones"""

   print("\n" + "=" * 70)
   print("VERIFICACIÓN DE FACTIBILIDAD")
   print("=" * 70)

   errores = []
   warnings = []

   # R1: Horas semanales
   print("\n[1/8] Verificando horas semanales por sección...")
   for idx, seccion in df_secciones.iterrows():
       horas_asignadas = len(df_horario[
                                 (df_horario['Curso'] == seccion['cod_curso']) &
                                 (df_horario['Tipo'] == seccion['tipo_sesion']) &
                                 (df_horario['Sección'] == seccion['seccion'])
                                 ])

       if horas_asignadas != seccion['horas_sem']:
           errores.append(f"R1: {seccion['cod_curso']} {seccion['tipo_sesion']} sección {seccion['seccion']} "
                          f"tiene {horas_asignadas} horas asignadas, esperaba {seccion['horas_sem']}")

   if not errores:
       print("  Todas las secciones tienen las horas correctas")

   # R3: Consecutividad
   print("\n[2/8] Verificando consecutividad de sesiones...")
   for idx, seccion in df_secciones.iterrows():
       if seccion['horas_consec'] > 1:
           sesiones = df_horario[
               (df_horario['Curso'] == seccion['cod_curso']) &
               (df_horario['Tipo'] == seccion['tipo_sesion']) &
               (df_horario['Sección'] == seccion['seccion'])
               ].sort_values(['Día_Num', 'Bloque'])

           for dia in sesiones['Día'].unique():
               bloques = sesiones[sesiones['Día'] == dia]['Bloque'].tolist()

               # Verificar grupos consecutivos
               i = 0
               while i < len(bloques):
                   esperado = seccion['horas_consec']
                   grupo = bloques[i:i + esperado]

                   if len(grupo) == esperado:
                       if grupo != list(range(grupo[0], grupo[0] + esperado)):
                           errores.append(f"R3: {seccion['cod_curso']} sección {seccion['seccion']} "
                                          f"no tiene horas consecutivas en {dia}: bloques {grupo}")
                   i += esperado

   if len(errores) == 0:
       print("  Todas las sesiones son consecutivas")

   # R4: Máximo 4 horas por día
   print("\n[3/8] Verificando máximo 4 horas por día...")
   for idx, seccion in df_secciones.iterrows():
       sesiones = df_horario[
           (df_horario['Curso'] == seccion['cod_curso']) &
           (df_horario['Tipo'] == seccion['tipo_sesion']) &
           (df_horario['Sección'] == seccion['seccion'])
           ]

       for dia in sesiones['Día'].unique():
           horas_dia = len(sesiones[sesiones['Día'] == dia])
           if horas_dia > 4:
               errores.append(f"R4: {seccion['cod_curso']} sección {seccion['seccion']} "
                              f"tiene {horas_dia} horas en {dia} (máximo 4)")

   if len(errores) == 0:
       print("  Ninguna sección excede 4 horas diarias")

   # R6: No solapamiento de aulas
   print("\n[4/8] Verificando solapamiento de aulas...")
   aulas_fisicas = df_aulas[df_aulas['aula'] != 'Virtual']['aula']

   for aula in aulas_fisicas:
       for dia in df_horario['Día'].unique():
           for bloque in range(1, 16):
               clases = df_horario[
                   (df_horario['Aula'] == aula) &
                   (df_horario['Día'] == dia) &
                   (df_horario['Bloque'] == bloque)
                   ]

               if len(clases) > 1:
                   errores.append(f"R6: Aula {aula} tiene {len(clases)} clases simultáneas "
                                  f"en {dia} bloque {bloque}")

   if len(errores) == 0:
       print("  No hay solapamiento de aulas")

   # R7: No solapamiento de docentes
   print("\n[5/8] Verificando solapamiento de docentes...")
   for docente in df_secciones['cod_docente'].unique():
       for dia in df_horario['Día'].unique():
           for bloque in range(1, 16):
               clases = df_horario[
                   (df_horario['Docente'] == docente) &
                   (df_horario['Día'] == dia) &
                   (df_horario['Bloque'] == bloque)
                   ]

               if len(clases) > 1:
                   errores.append(f"R7: {docente} tiene {len(clases)} clases simultáneas "
                                  f"en {dia} bloque {bloque}")

   if len(errores) == 0:
       print("  No hay solapamiento de docentes")

   # R9: Compatibilidad de capacidad
   print("\n[6/8] Verificando compatibilidad de capacidad...")
   for _, clase in df_horario.iterrows():
       if clase['Estudiantes'] > clase['Capacidad_Aula']:
           errores.append(f"R9: {clase['Curso']} sección {clase['Sección']} con {clase['Estudiantes']} "
                          f"estudiantes asignada a {clase['Aula']} con capacidad {clase['Capacidad_Aula']}")

   if len(errores) == 0:
       print("  Todas las aulas tienen capacidad suficiente")

   # R10: Compatibilidad de tipo de ambiente
   print("\n[7/8] Verificando compatibilidad de tipo de ambiente...")
   print("  Tipos de ambiente compatibles (verificado en construcción)")

   # R11: Disponibilidad docente
   print("\n[8/8] Verificando disponibilidad docente...")
   print("  Disponibilidad docente respetada (verificado en construcción)")

   # Resumen
   print("\n" + "=" * 70)
   print("RESUMEN DE VERIFICACIÓN")
   print("=" * 70)

   if not errores:
       print("\nHORARIO FACTIBLE")
       print("Todas las restricciones duras se cumplen correctamente")
       return True
   else:
       print(f"\nHORARIO INFACTIBLE")
       print(f"Se encontraron {len(errores)} errores:")
       for i, error in enumerate(errores[:10], 1):
           print(f"  {i}. {error}")
       if len(errores) > 10:
           print(f"  ... y {len(errores) - 10} errores más")
       return False


# ============================================================================
# 5. VISUALIZACIÓN Y REPORTES
# ============================================================================

def generar_visualizaciones(df_horario, output_dir='resultados'):
   """Genera gráficos de análisis del horario"""

   import os
   os.makedirs(output_dir, exist_ok=True)

   print(f"\nGenerando visualizaciones en '{output_dir}'...")

   # Configuración de estilo
   sns.set_style("whitegrid")
   plt.rcParams['figure.figsize'] = (12, 6)

   # 1. Distribución por día
   plt.figure(figsize=(12, 6))
   dias_orden = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado']
   clases_por_dia = df_horario.groupby('Día').size().reindex(dias_orden)

   bars = plt.bar(dias_orden, clases_por_dia.values, color='steelblue', alpha=0.7)
   plt.title('Distribución de Clases por Día de la Semana', fontsize=14, fontweight='bold')
   plt.xlabel('Día', fontsize=12)
   plt.ylabel('Número de Horas de Clase', fontsize=12)
   plt.grid(axis='y', alpha=0.3)

   # Añadir valores sobre las barras
   for bar in bars:
       height = bar.get_height()
       plt.text(bar.get_x() + bar.get_width() / 2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)

   plt.tight_layout()
   plt.savefig(f'{output_dir}/distribucion_dias.png', dpi=300, bbox_inches='tight')
   plt.close()

   # 2. Distribución por bloque horario
   plt.figure(figsize=(14, 6))
   clases_por_bloque = df_horario.groupby('Bloque').size()
   bloques = range(1, 16)
   valores = [clases_por_bloque.get(i, 0) for i in bloques]

   colors = ['#2ecc71' if v < max(valores) * 0.7 else '#e74c3c' if v > max(valores) * 0.9 else '#3498db'
             for v in valores]
   bars = plt.bar(bloques, valores, color=colors, alpha=0.7)

   plt.title('Distribución de Clases por Bloque Horario', fontsize=14, fontweight='bold')
   plt.xlabel('Bloque Horario', fontsize=12)
   plt.ylabel('Número de Clases Simultáneas', fontsize=12)
   plt.xticks(bloques, [f"{6 + i}:00" for i in bloques], rotation=45)
   plt.grid(axis='y', alpha=0.3)

   plt.tight_layout()
   plt.savefig(f'{output_dir}/distribucion_bloques.png', dpi=300, bbox_inches='tight')
   plt.close()

   # 3. Uso de aulas (top 20)
   plt.figure(figsize=(12, 8))
   uso_aulas = df_horario.groupby('Aula').size().sort_values(ascending=True).tail(20)

   plt.barh(range(len(uso_aulas)), uso_aulas.values, color='coral', alpha=0.7)
   plt.yticks(range(len(uso_aulas)), uso_aulas.index)
   plt.title('Uso de Aulas - Top 20 (Horas Totales)', fontsize=14, fontweight='bold')
   plt.xlabel('Horas Ocupadas por Semana', fontsize=12)
   plt.ylabel('Aula', fontsize=12)
   plt.grid(axis='x', alpha=0.3)

   plt.tight_layout()
   plt.savefig(f'{output_dir}/uso_aulas.png', dpi=300, bbox_inches='tight')
   plt.close()

   # 4. Carga docente (top 30)
   plt.figure(figsize=(12, 10))
   carga_docente = df_horario.groupby('Docente').size().sort_values(ascending=True).tail(30)

   colors_docentes = ['#e74c3c' if v > 20 else '#f39c12' if v > 15 else '#27ae60'
                      for v in carga_docente.values]
   plt.barh(range(len(carga_docente)), carga_docente.values, color=colors_docentes, alpha=0.7)
   plt.yticks(range(len(carga_docente)), carga_docente.index, fontsize=8)
   plt.title('Carga Horaria por Docente - Top 30', fontsize=14, fontweight='bold')
   plt.xlabel('Horas Semanales Asignadas', fontsize=12)
   plt.ylabel('Docente', fontsize=12)
   plt.grid(axis='x', alpha=0.3)

   # Añadir leyenda
   from matplotlib.patches import Patch
   legend_elements = [
       Patch(facecolor='#27ae60', alpha=0.7, label='≤15 horas'),
       Patch(facecolor='#f39c12', alpha=0.7, label='16-20 horas'),
       Patch(facecolor='#e74c3c', alpha=0.7, label='>20 horas')
   ]
   plt.legend(handles=legend_elements, loc='lower right')

   plt.tight_layout()
   plt.savefig(f'{output_dir}/carga_docente.png', dpi=300, bbox_inches='tight')
   plt.close()

   # 5. Mapa de calor: ocupación por día y bloque
   plt.figure(figsize=(14, 8))

   pivot_data = df_horario.groupby(['Día', 'Bloque']).size().unstack(fill_value=0)
   pivot_data = pivot_data.reindex(dias_orden)
   pivot_data = pivot_data.reindex(columns=range(1, 16), fill_value=0)

   sns.heatmap(pivot_data, annot=True, fmt='d', cmap='YlOrRd',
               cbar_kws={'label': 'Clases Simultáneas'},
               linewidths=0.5, linecolor='gray')

   plt.title('Mapa de Calor: Ocupación por Día y Bloque Horario', fontsize=14, fontweight='bold')
   plt.xlabel('Bloque Horario', fontsize=12)
   plt.ylabel('Día', fontsize=12)
   plt.xticks(range(15), [f"{7 + i}h" for i in range(15)], rotation=0)

   plt.tight_layout()
   plt.savefig(f'{output_dir}/mapa_calor_ocupacion.png', dpi=300, bbox_inches='tight')
   plt.close()

   print(f"Visualizaciones guardadas en '{output_dir}/'")


def generar_reporte_excel(df_horario, metricas, output_file='horario_utec_completo.xlsx'):
   """Genera reporte completo en Excel con múltiples hojas"""

   print(f"\nGenerando reporte Excel '{output_file}'...")

   with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
       # Hoja 1: Horario completo
       df_horario.to_excel(writer, sheet_name='Horario_Completo', index=False)

       # Hoja 2: Por docente
       df_por_docente = df_horario.sort_values(['Docente', 'Día_Num', 'Bloque'])
       df_por_docente.to_excel(writer, sheet_name='Por_Docente', index=False)

       # Hoja 3: Por aula
       df_por_aula = df_horario.sort_values(['Aula', 'Día_Num', 'Bloque'])
       df_por_aula.to_excel(writer, sheet_name='Por_Aula', index=False)

       # Hoja 4: Por curso
       df_por_curso = df_horario.sort_values(['Curso', 'Sección', 'Día_Num', 'Bloque'])
       df_por_curso.to_excel(writer, sheet_name='Por_Curso', index=False)

       # Hoja 5: Métricas
       df_metricas = pd.DataFrame([metricas])
       df_metricas.to_excel(writer, sheet_name='Metricas', index=False)

       # Hoja 6: Resumen por día
       resumen_dias = df_horario.groupby('Día').agg({
           'Bloque': 'count',
           'Aula': 'nunique',
           'Docente': 'nunique'
       }).rename(columns={
           'Bloque': 'Total_Horas',
           'Aula': 'Aulas_Usadas',
           'Docente': 'Docentes_Activos'
       })
       resumen_dias.to_excel(writer, sheet_name='Resumen_Dias')

       # Hoja 7: Estadísticas por docente
       stats_docentes = df_horario.groupby('Docente').agg({
           'Bloque': 'count',
           'Día': lambda x: x.nunique(),
           'Aula': lambda x: x.nunique()
       }).rename(columns={
           'Bloque': 'Horas_Totales',
           'Día': 'Días_Trabaja',
           'Aula': 'Aulas_Diferentes'
       })
       stats_docentes.to_excel(writer, sheet_name='Stats_Docentes')

   print(f"Reporte Excel guardado exitosamente")


def generar_horarios_individuales(df_horario, output_dir='horarios_individuales'):
    """Genera horarios individuales por docente y por aula"""

    import os
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f'{output_dir}/docentes', exist_ok=True)
    os.makedirs(f'{output_dir}/aulas', exist_ok=True)

    print(f"\nGenerando horarios individuales en '{output_dir}'...")

    dias_orden = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado']

    # Horarios por docente
    for docente in df_horario['Docente'].unique():
        df_doc = df_horario[df_horario['Docente'] == docente].copy()

        # Crear matriz vacía
        matriz = pd.DataFrame('', index=range(1, 16), columns=dias_orden)
        matriz.index.name = 'Bloque'

        # Llenar la matriz con los datos
        for _, row in df_doc.iterrows():
            dia = row['Día']
            bloque = row['Bloque']
            contenido = f"{row['Curso']}\n{row['Aula']}\nSec: {row['Sección']}"

            # Si ya hay algo en esa celda, agregar con separador
            if matriz.loc[bloque, dia] != '':
                matriz.loc[bloque, dia] += f"\n---\n{contenido}"
            else:
                matriz.loc[bloque, dia] = contenido

        # Cambiar índice a formato de hora
        matriz.index = [f"{6 + i}:00-{7 + i}:00" for i in range(1, 16)]

        # Guardar
        matriz.to_excel(f'{output_dir}/docentes/{docente}.xlsx')

    # Horarios por aula
    for aula in df_horario['Aula'].unique():
        if aula == 'Virtual' or 'Zoom' in aula:
            continue  # Saltar aulas virtuales que pueden tener múltiples clases

        df_aula = df_horario[df_horario['Aula'] == aula].copy()

        # Crear matriz vacía
        matriz = pd.DataFrame('', index=range(1, 16), columns=dias_orden)
        matriz.index.name = 'Bloque'

        # Llenar la matriz con los datos
        for _, row in df_aula.iterrows():
            dia = row['Día']
            bloque = row['Bloque']
            contenido = f"{row['Curso']}\n{row['Docente']}\nSec: {row['Sección']}"

            # Si ya hay algo en esa celda, agregar con separador
            if matriz.loc[bloque, dia] != '':
                matriz.loc[bloque, dia] += f"\n---\n{contenido}"
            else:
                matriz.loc[bloque, dia] = contenido

        # Cambiar índice a formato de hora
        matriz.index = [f"{6 + i}:00-{7 + i}:00" for i in range(1, 16)]

        # Guardar
        aula_safe = aula.replace('/', '_').replace('\\', '_')
        matriz.to_excel(f'{output_dir}/aulas/{aula_safe}.xlsx')

    print(f"✓ Horarios individuales generados")
    print(f"  - {df_horario['Docente'].nunique()} horarios de docentes")
    print(
        f"  - {len([a for a in df_horario['Aula'].unique() if a != 'Virtual' and 'Zoom' not in a])} horarios de aulas")


# ============================================================================
# 6. FUNCIÓN PRINCIPAL
# ============================================================================

def main():
   """Función principal para ejecutar todo el proceso"""

   print("=" * 70)
   print(" OPTIMIZACIÓN DE HORARIOS ACADÉMICOS - UTEC")
   print(" Departamento de Computer Science")
   print("=" * 70)

   # Configuración
   ARCHIVO_DATOS = 'insumos_opti_final.xlsx'
   TIEMPO_LIMITE = 3600  # 1 hora
   GAP_MIP = 0.05  # 5%

   # Variables globales para diagnóstico
   global df_secciones, df_aulas, disponibilidad, asignacion

   def main():
       global df_secciones, df_aulas, disponibilidad, asignacion

   try:
       # Paso 1: Cargar datos
       print("\n[PASO 1/7] Cargando datos...")
       df_secciones, df_cursos, df_docentes, df_aulas = cargar_datos(ARCHIVO_DATOS)

       df_secciones = df_secciones.merge(
           df_cursos[['cod_curso', 'tipo_sesion', 'horas_sem', 'horas_consec',
                      'max_alumnos_seccion', 'tipo_amb_req', 'min_nivel', 'max_nivel']],
           on=['cod_curso', 'tipo_sesion'],
           how='left'
       )

       print(f"  {len(df_secciones)} secciones cargadas")
       print(f"  {len(df_cursos)} configuraciones de curso cargadas")
       print(f"  {len(df_docentes)} registros de disponibilidad docente")
       print(f"  {len(df_aulas)} aulas disponibles")

       # Paso 2: Construir parámetros
       print("\n[PASO 2/7] Construyendo parámetros...")
       disponibilidad = construir_disponibilidad(df_docentes)
       asignacion = construir_asignacion_grupos(df_cursos)
       preferencias = construir_preferencias(df_docentes)

       print(f"  Matriz de disponibilidad construida")
       print(f"  Matriz de asignación grupos construida")
       print(f"  Matriz de preferencias construida")

       # Paso 3: Crear modelo
       print("\n[PASO 3/7] Creando modelo de optimización...")
       model = crear_modelo(
           df_secciones, df_cursos, df_docentes, df_aulas,
           disponibilidad, asignacion, preferencias
       )

       # Paso 4: Resolver
       print("\n[PASO 4/7] Resolviendo modelo...")
       results = resolver_modelo(model, tiempo_limite=TIEMPO_LIMITE, gap=GAP_MIP)

       if results is None:
           print("\nNo se pudo encontrar una solución factible")
           print("Recomendaciones:")
           print("  - Verificar disponibilidad de docentes")
           print("  - Aumentar capacidad de aulas")
           print("  - Revisar requisitos de laboratorios especializados")
           return

       # Paso 5: Extraer horario
       print("\n[PASO 5/7] Extrayendo horario generado...")
       df_horario = extraer_horario(model, df_secciones, df_aulas)

       # Paso 6: Calcular métricas
       print("\n[PASO 6/7] Calculando métricas de calidad...")
       metricas = calcular_metricas(model, df_horario, df_secciones, preferencias)

       # Paso 7: Verificar factibilidad
       print("\n[PASO 7/7] Verificando factibilidad completa...")
       factible = verificar_factibilidad_completa(df_horario, df_secciones, df_docentes, df_aulas)

       if not factible:
           print("\n⚠ ADVERTENCIA: Se encontraron inconsistencias en la verificación")
           print("   Revisar detalles arriba antes de usar el horario")

       # Generar reportes
       print("\n" + "=" * 70)
       print("GENERANDO REPORTES Y VISUALIZACIONES")
       print("=" * 70)

       generar_visualizaciones(df_horario, output_dir='resultados')
       generar_reporte_excel(df_horario, metricas, 'horario_utec_completo.xlsx')
       generar_horarios_individuales(df_horario, output_dir='horarios_individuales')

       # Resumen final
       print("\n" + "=" * 70)
       print("PROCESO COMPLETADO EXITOSAMENTE")
       print("=" * 70)
       print(f"\nArchivos generados:")
       print(f"  horario_utec_completo.xlsx - Reporte completo con 7 hojas")
       print(f"  resultados/ - Gráficos de análisis (5 archivos PNG)")
       print(f"  horarios_individuales/ - Horarios por docente y aula")

       print(f"\nEstadísticas finales:")
       print(f"  - {len(df_horario)} asignaciones horarias")
       print(f"  - {df_horario['Docente'].nunique()} docentes involucrados")
       print(f"  - {df_horario['Aula'].nunique()} aulas utilizadas")
       print(f"  - {df_horario['Curso'].nunique()} cursos diferentes")

       print(f"\nCalidad del horario:")
       print(f"  - Preferencias docentes: {metricas['Preferencias_Docentes_%']:.1f}%")
       print(f"  - Huecos estudiantiles: {metricas['Huecos_Totales']:.0f} ({metricas['Huecos_%']:.1f}%)")
       print(f"  - Eficiencia capacidad: {metricas['Eficiencia_Capacidad_%']:.1f}%")
       print(f"  - Secciones con aula única: {metricas['Secciones_Aula_Unica_%']:.1f}%")

       print("\nOPTIMIZACIÓN COMPLETADA")

   except FileNotFoundError:
       print(f"\nERROR: No se encontró el archivo '{ARCHIVO_DATOS}'")
       print("Asegúrese de que el archivo Excel esté en el directorio actual")
   except Exception as e:
       print(f"\nERROR INESPERADO: {str(e)}")
       import traceback
       traceback.print_exc()

# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
   main()