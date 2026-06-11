# horarios utec

proyecto de optimización para generación de horarios académicos con restricciones complejas

------------------------------------------------------------------------

## sobre el proyecto

este fue un trabajo en grupo desarrollado en el curso de optimización (DS2011) por el grupo 5. el objetivo fue crear un sistema automatizado para generar horarios de clases considerando múltiples restricciones y preferencias.

------------------------------------------------------------------------

## tecnologías utilizadas

-   **pyomo** - modelado matemático y programación lineal entera mixta
-   **highs** - solver de optimización
-   **pandas** - manipulación de datos
-   **numpy** - cálculos numéricos
-   **matplotlib & seaborn** - visualización de resultados

------------------------------------------------------------------------

## características

-   asignación automática de horarios para secciones, docentes y aulas
-   restricciones de disponibilidad docente
-   compatibilidad de tipos de ambientes (laboratorios, aulas teóricas, virtuales)
-   precedencia entre sesiones de teoría y laboratorio
-   optimización de preferencias horarias de docentes
-   minimización de huecos en horarios estudiantiles
-   eficiencia en uso de capacidad de aulas

------------------------------------------------------------------------

## estructura del proyecto

```         
opti/
├── horarios.py              # modelo principal de optimización
├── insumos_opti_final.xlsx # datos de entrada (cursos, docentes, aulas)
├── horario_utec_completo.xlsx # horario generado
├── horarios_individuales/  # horarios por docente
└── resultados/              # métricas y análisis
```

------------------------------------------------------------------------

## cómo usarlo

1.  instalar dependencias:

``` bash
pip install pyomo pandas numpy matplotlib seaborn highspy
```

2.  preparar el archivo excel con los datos de entrada (secciones, cursos, docentes, aulas)

3.  ejecutar el modelo:

``` bash
python horarios.py
```

4.  revisar los resultados en la carpeta `resultados/`

------------------------------------------------------------------------

## restricciones implementadas

-   **r1:** cumplimiento de horas semanales por sección
-   **r2:** definición de asignación de horarios
-   **r3:** consecutividad de bloques horarios
-   **r4:** máximo 4 horas por día por sección
-   **r5:** precedencia teoría → laboratorio
-   **r6:** no solapamiento de aulas
-   **r7:** no solapamiento de docentes
-   **r8:** no solapamiento de grupos estudiantiles
-   **r9:** capacidad de aula vs tamaño de sección
-   **r10:** compatibilidad de tipo de ambiente
-   **r11:** disponibilidad docente

------------------------------------------------------------------------

## función objetivo

maximiza: - preferencias docentes (30%) - minimización de huecos estudiantiles (40%) - eficiencia de capacidad de aulas (20%) - estabilidad de asignación de aulas (10%)

------------------------------------------------------------------------

## autores

grupo 5 - curso optimización (DS2011) noviembre 2025

------------------------------------------------------------------------

## notas

el modelo incluye diagnóstico automático de infactibilidad para identificar rápidamente problemas en los datos de entrada cuando no existe solución factible.
