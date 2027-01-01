# Revisión local de las lecciones de Streamlit

Se probaron las 11 lecciones de Start, las 10 de Test y las 10 de Explore con Streamlit AppTest. Las 31 abrieron por separado y también en un recorrido continuo desde Home. Se repitieron los tramos modificados después de las correcciones.

## Estructura y navegación

- Las 31 lecciones usan la cabecera común y cuatro etapas. Read abre la actividad, la segunda pestaña propone una acción, Test contrasta los resultados y Decide cierra la práctica. Se unificó la tercera pestaña de Test 9.
- En cada lección se ensayó una respuesta incorrecta y una correcta para comprobar la retroalimentación.
- Se contrastaron el catálogo y las rutas de Home con los archivos locales, los 30 destinos de avance y 22 enlaces internos adicionales con destino literal.
- Se actualizaron los controles de ancho que usaban una opción obsoleta en Home y las primeras actividades.

## Transferencias comprobadas

| Recorrido | Evidencia y pasos para repetirlo |
|---|---|
| Start 2 → 3 → 4 | En Montefrío se repitió el relleno a partir del levantamiento original. Se seleccionó una rama y se comprobó que la fila, la columna y el umbral de 0,75 ha llegaran a la delimitación. |
| Start 6–9 → 10 | En cada práctica hay que pulsar **Keep** y en Start 10 elegir **This session** para cada factor. Se comprobó el uso de factores distintos de los valores iniciales y se activaron las ocho formulaciones. Start 9 también permite elegir el relieve de Start 8. |
| Start 5 y 10 → 11 → Test 4 | Se verificó la selección de ambas fuentes de sesión, la coincidencia del mapa de erosión bruta y la disponibilidad del balance en Test 4. |
| Test 1 → 2 → 3 | Se comparó el diseño de muestreo y se comprobó el mapa de partida del análisis de incertidumbre. |
| Test 4 y 5 → 6 → 7 → 8 → 9 → 10 | Se comprobaron las fuentes de la comparación histórica y actual, la continuidad del sitio, los dos experimentos de Monte Carlo y la ecuación de agua. Tras congelar la calibración automática, se verificó la selección de las soluciones en validación. |
| Explore 1 y Start 10 → Explore 2 → 3 | Se verificó la opción de valle sintético y se cambió al caso real de Montefrío. Se comparó el mapa con Start 10 y se comprobó la fuente en Explore 3. |
| Explore 3 → 4 → 5 → 6 → 7 | Se congeló el escenario y se guardó cada comparación. Se contrastaron el método de corrección, el cambio relativo de erosividad, la serie mensual de R y la de C. |
| Explore 7 → 8 → 9 → 10 | Se comparó la pérdida total de partida, se fijó un presupuesto de 3500 y se guardaron 400 simulaciones pareadas. La decisión final conservó el presupuesto y se verificó la integridad del ZIP y el número de filas de losses.csv. |

Los resultados guardados en memoria pertenecen a la sesión actual. Tras modificar un experimento hay que volver a guardarlo y recalcular las etapas posteriores. Para conservarlo fuera de la sesión, conviene descargar la exportación disponible. El orden de navegación no implica que cada actividad deba consumir los resultados de la anterior.

## Repetir las pruebas

Desde la raíz del proyecto con el entorno de la aplicación activo, ejecutar ambos comandos por separado.

```powershell
python tests/streamlit_course.py
python tests/streamlit_transfers.py
```

Para repetir solo algunas páginas se pueden pasar sus posiciones del catálogo, por ejemplo `python tests/streamlit_course.py 2 3 4`.

## Alcance

AppTest comprueba la ejecución, los elementos de la interfaz y el estado de sesión. El recorrido cubre casos seleccionados y no agota todas las combinaciones de parámetros o cuencas. Queda pendiente la inspección en navegador de los mapas interactivos, los gestos táctiles y el diseño en móvil y escritorio. No se verificó el despliegue en Community Cloud. La batería científica independiente de iMPACTools requiere pytest, ausente en el entorno utilizado.
