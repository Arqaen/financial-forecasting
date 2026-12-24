# Plan de validación temporal anidada con ventana expansiva

**Objetivo.** Comprobar si volver a elegir el modelo cada enero, usando solo resultados ya conocidos, mejora la detección de rentabilidades no positivas del S&P 500 y aporta valor frente a invertir 100 unidades todos los meses mediante DCA.

**Estado.** Evaluación completa y verificada. El protocolo se fijó antes de ejecutar el entrenamiento anidado. Se reutilizaron los checkpoints de la búsqueda corregida para el control con ajuste histórico y se generaron nuevas predicciones para el ajuste con todo el histórico maduro. El [informe consolidado](models/backtest/nested/annual-1995-2020-v1/report.md), el [Excel filtrable](models/backtest/nested/annual-1995-2020-v1/results.xlsx) y el [manifiesto de auditoría](models/backtest/nested/annual-1995-2020-v1/report_manifest.json) contienen los resultados.

**Decisiones de ejecución.** El ranking descriptivo de setups individuales mostrará las predicciones OOS de cada identidad fija y su regla económica estimada cada enero, con un respaldo común por insuficiencia de muestra. La estrategia anual se selecciona exclusivamente por AP₀ maduro y Brier; además se registra el selector restringido a modelos individuales como comparación predefinida. El liderazgo retrospectivo de un candidato fijo se interpreta como resultado descriptivo del periodo evaluado. La comparación de alertas internas usa la equivalencia entre maximizar patrimonio terminal y XIRR en carteras con idénticos flujos y fechas. Los checkpoints del ajuste histórico se aceptan después de verificar la huella de su código y datos, el calendario y las variables de cada ventana, y se completan los años 2000–2004 que faltaban. El panel archivado desde 1972 se calcula una sola vez y se reutiliza el tramo 1982 en adelante en el piloto principal.

## 1. Qué vamos a comparar

| Experimento | Datos y alcance | Pregunta |
|---|---|---|
| Principal | 36 meses, cuatro variables archivadas, 82 configuraciones individuales y sus combinaciones | ¿Mejora el procedimiento con información disponible en cada fecha? |
| Búsqueda completa | Seis horizontes, panel híbrido con ERP corregido, 1.476 configuraciones individuales y sus combinaciones | ¿Qué cambia al sustituir la selección fija de 1982–1999 por selección anual? |
| Controles | DCA, prevalencia histórica de clase 0, LightGBM oficial y selección fija del estudio corregido | ¿De dónde procede una posible mejora? |

El horizonte principal será **36 meses** por continuidad con el [backtest de referencia](scripts/run_reference_backtest.py). La comparación principal cubrirá enero de 1995 a diciembre de 2020. Publicar también la extensión hasta diciembre de 2022 a 36 meses. Los demás horizontes serán exploratorios. Fijar estas decisiones antes de consultar los resultados del nuevo experimento.

## 2. Calendario y disponibilidad de la información

- **Historia de entrenamiento** desde enero de 1962. La ventana crece cada año y conserva todas las observaciones admisibles.
- **Validación interna** desde enero de 1982. Cada candidato genera predicciones mensuales con un ajuste nuevo cada enero. Guardarlas tal como se habrían emitido en cada fecha.
- **Evaluación externa** desde enero de 1995. Cada enero se repite la selección completa. Congelar el modelo, las variables, los hiperparámetros y la regla de alerta durante los 12 meses siguientes. Actualizar los valores de entrada en cada cierre mensual.
- **Informe** por bloques de cinco años y por calendario completo. Los bloques sirven para medir estabilidad. La selección sigue siendo anual dentro de cada bloque.

Para una señal del mes `t` y un horizonte `h`, la clase 0 significa `Close[t+h] <= Close[t]`. Sea `O` el cierre del primer mes del año que se va a predecir. Una etiqueta se puede usar solo si `fin_de_mes(t + h) < O`. Aplicar la misma regla en cada origen interno y externo. Trabajar con meses naturales y comprobar que el índice mensual esté completo.

### Ejemplo a 36 meses

| Enero de selección | Predicciones internas que ya pueden puntuarse | Casos de clase 0 | Predicciones externas |
|---|---|---:|---|
| 1995 | Ene 1982 – dic 1991 | 2 | Ene–dic 1995 |
| 2000 | Ene 1982 – dic 1996 | 2 | Ene–dic 2000 |
| 2005 | Ene 1982 – dic 2001 | 37 | Ene–dic 2005 |
| 2010 | Ene 1982 – dic 2006 | 53 | Ene–dic 2010 |
| 2015 | Ene 1982 – dic 2011 | 71 | Ene–dic 2015 |
| 2020 | Ene 1982 – dic 2016 | 71 | Ene–dic 2020 |

En enero de 2005 se conoce el resultado de diciembre de 2001, que venció en diciembre de 2004. El de enero de 2002 vence en el propio mes de selección y queda excluido. En enero de 2006 se incorpora otro año de resultados. Una predicción externa pasada puede entrar en la selección futura una vez vencida, sin modificar la decisión original.

### Comprobaciones para los seis horizontes

| Horizonte | Última señal interna admisible en enero de 2005 | Casos de clase 0 desde 1982 | Primer enero con muestra suficiente¹ | Casos de clase 0 externos en 1995–2020 |
|---|---|---:|---:|---:|
| 6 meses | Jun 2004 | 72 | 1995 | 84 |
| 12 meses | Dic 2003 | 57 | 1995 | 68 |
| 24 meses | Dic 2002 | 35 | 2002 | 63 |
| 36 meses | Dic 2001 | 37 | 2003 | 69 |
| 48 meses | Dic 2000 | 33 | 2004 | 79 |
| 60 meses | Dic 1999 | 28 | 2004 | 83 |

¹ Regla operativa propuesta para poder seleccionar entre candidatos con predicciones completas. Exigir al menos 120 meses internos ya vencidos y 10 observaciones de cada clase. Son mínimos de trabajo, sin garantía de independencia estadística. Mostrar también cuántas ventanas adversas sin solapamiento hay.

**Si falta muestra**, emitir como puntuación de referencia la prevalencia de clase 0 del entrenamiento ya vencido e invertir por DCA. Registrar el motivo. A 36 meses esto cubre 1995–2002. Incluir esos meses en el resultado de la estrategia completa y desglosar por separado el rendimiento desde la activación del selector. No atribuir al modelo los años cubiertos por DCA.

> **Límite importante a 36 meses.** De los 69 meses adversos de 1995–2020, 35 corresponden al periodo de respaldo. Los 34 restantes se concentran en 2005–2008. Ampliar el calendario externo hasta 1995 por sí solo deja al selector expuesto a un único episodio adverso.

**Prueba adicional para cubrir la crisis puntocom.** Repetir el piloto archivado a 36 meses iniciando las predicciones internas en enero de 1972, diez años después del inicio de la serie. En ese primer ajuste hay 84 etiquetas maduras y solo el desempleo cumple el mínimo de cobertura. Para enero de 1995 se obtienen 29 casos adversos internos frente a 2 con inicio en 1982. Verificar los primeros ajustes, mantener el resto de las reglas y publicar ambas variantes aunque una salga peor. Esta comparación será exploratoria porque ya conocemos la distribución histórica.

## 3. Datos y espacio de búsqueda

### Panel archivado

Usar [archived_features.csv](models/reference/archived_features.csv) con `credit_spread`, `unemp_change_12m`, `m2_yoy` y `permit_yoy`. Verificar las fechas de observación y conservar las ausencias. Excluir el ERP porque el P/E histórico carece de fechas de publicación verificadas. Una sola política de variables, 41 configuraciones entre las seis familias y dos opciones de sobremuestreo dan 82 candidatos a 36 meses.

### Panel híbrido con ERP corregido

Reproducir el universo del estudio `05770b1` con `ERP = 1 / sp500_pe_ratio - DGS10 / 100`. Conservar `HOUST` y `TOTALSA` en niveles como en la búsqueda original. Verificar los datos contra el [manifiesto de la repetición corregida](../estudio-oversampling/grid-multihorizonte-erp-corregido/manifest.json). El panel contiene series revisadas y debe identificarse como híbrido en todos los informes.

| Modelo | Hiperparámetros que varían | Configuraciones |
|---|---|---:|
| XGBoost | Profundidad 1, 2, 4 × peso mínimo 5, 10 | 6 |
| Regresión logística L2 | C de 0,01, 0,1, 1, 10, 100 | 5 |
| Random Forest | Profundidad 2, 4, 8 × mínimo por hoja 4, 8, 16 | 9 |
| Extra Trees | Profundidad 2, 4, 8 × mínimo por hoja 4, 8, 16 | 9 |
| HistGradientBoosting | Hojas 3, 7, 15 × tasa 0,025, 0,05 | 6 |
| LightGBM | Hojas 3, 7, 15 × tasa 0,025, 0,05 | 6 |

Cruzar los 41 ajustes con seis horizontes, tres políticas de variables y dos opciones de sobremuestreo. Resultado esperado de **1.476 candidatos individuales en 216 grupos**. Mantener el resto de parámetros de la [búsqueda original](docs/experiments/multihorizon-grid/methodology.md).

## 4. Algoritmo de cada enero

### A. Generar el histórico de predicciones internas

1. Para cada enero interno, construir la muestra con etiquetas vencidas antes de ese origen. Usar solo datos disponibles cuando se habría emitido cada señal.
2. Elegir las variables sobre el entrenamiento original. Exigir 60 valores presentes y variación. En el panel híbrido, comparar las cinco variables originales, el conjunto amplio y hasta ocho por correlación absoluta de Spearman con la etiqueta. Descartar redundancias con correlación absoluta de al menos 0,90.
3. Ajustar imputación y escalado dentro del entrenamiento. Probar sin sobremuestreo y con duplicación de clase 0 hasta 1:1, semilla 42, limitada al ajuste. Mantener la distribución observada en validación y evaluación.
4. Para XGBoost reservar el último 20 % del histórico maduro para parada temprana y purgar el tramo de ajuste antes de esa reserva. Ajustar las transformaciones y seleccionar variables de ese paso solo en el tramo anterior. Si algún tramo tiene una sola clase o la purga deja el ajuste sin variables elegibles, omitir la parada temprana y usar 100 árboles como valor fijo propuesto. Reajustar con el número de árboles decidido y todo el histórico maduro. Los demás modelos usan directamente ese histórico.
5. Guardar la puntuación de clase 0 de cada mes y candidato. Ante una sola clase de entrenamiento o ausencia de variables elegibles, guardar la prevalencia histórica y marcar la incidencia. Un fallo de ejecución debe detener el grupo y quedar registrado.

### B. Elegir modelo e hiperparámetros

1. En el enero externo, filtrar las predicciones internas por vencimiento. Aplicar la regla de muestra mínima de la sección 2. Comparar candidatos sobre las mismas fechas y exigir cobertura completa.
2. Dentro de cada grupo, ordenar por AP₀ agregado de todas las predicciones internas maduras. Desempatar por menor Brier y después por identificador estable. Informar el cociente AP₀ / prevalencia. Con el mismo calendario y horizonte, ambos criterios de AP₀ producen el mismo orden.
3. Para cada combinación de horizonte, variables y sobremuestreo, comparar las 57 medias equiponderadas de dos a seis ganadores de familia. Usar el mismo criterio para elegir entre modelos individuales y combinaciones. Registrar miembros y parámetros de cada uno.
4. Elegir **una política por horizonte y panel** con ese criterio. Repetir el ranking omitiendo los últimos 12 meses internos como diagnóstico de estabilidad y registrar si cambia el ganador. Mantener la decisión inicial para evitar escoger el resultado más favorable a posteriori.

### C. Elegir la alerta y ejecutar el año externo

- Para el ganador, probar en sus predicciones internas los percentiles 80, 90 y 95 de la puntuación de riesgo, más la opción de comprar siempre. Activar la alerta cuando la puntuación supere estrictamente el corte. Guardar el valor numérico elegido durante todo el año.
- Usar un calendario interno común en el que incluso la compra aplazada se pudiera ejecutar antes de `O`. Valorar todas las alternativas al último cierre bursátil anterior a `O`. Maximizar la diferencia de XIRR frente a DCA y desempatar por menos alertas y después por mayor corte. Si ninguna mejora DCA o la XIRR no se puede estimar, comprar siempre.
- Reajustar el ganador con la misma receta del apartado A en el origen externo. Congelar la decisión antes de evaluar el año. Registrar puntuaciones aun cuando la política económica elegida sea DCA. Las puntuaciones tras sobremuestreo se tratarán como señales de ordenación sin calibrar.
- Al cierre de cada mes, invertir 100 unidades en la sesión siguiente o, si hay alerta, conservar esa aportación en efectivo y comprar en la primera sesión posterior al vencimiento. Mantener las posiciones anteriores. Pasar al enero siguiente sin consultar resultados aún pendientes.

## 5. Evaluación y criterio de decisión

**Métrica económica principal** · Diferencia de XIRR anualizada en puntos porcentuales frente a DCA, con aportaciones y fechas idénticas. Registrar también patrimonio final, ROI acumulado, caída máxima ajustada por aportaciones, alertas y tiempo en efectivo.

**Métrica predictiva principal** · AP₀ frente a la prevalencia. Añadir Brier frente a la prevalencia histórica disponible en cada origen, ROC-AUC, precisión, sensibilidad y falsas alarmas. Marcar AP₀ y ROC-AUC como no evaluables en bloques de una sola clase.

### Controles contables

Valorar al cierre del **2 de enero de 2026**. Usar el [índice de precios](models/data/sp500.csv), efectivo al 0 % y compras al cierre de la siguiente sesión, sin dividendos, costes ni impuestos en el escenario base. Iniciar cada comparación con cartera vacía y recalcular DCA en sus propias fechas.

| Calendario de señales | Aportaciones | Capital aportado | ROI de control de DCA |
|---|---:|---:|---:|
| 1995–2020 · común | 312 | 31.200 | 445,9907 % |
| 2005–2020 · comparación histórica | 192 | 19.200 | 332,0114 % |
| 1995–2022 · extensión a 36 meses | 336 | 33.600 | 418,7370 % |

### Cómo separar los efectos

1. En 2005–2020 reproducir el ganador por horizonte de la búsqueda corregida con parámetros fijos y umbral F1 de clase 1. Conservar su ajuste original. Evitar el ganador elegido por ROI de test.
2. Cambiar solo el calendario de selección por el anual con maduración por horizonte. Conservar los ajustes y umbrales históricos de cada candidato para aislar el efecto de volver a elegir.
3. Introducir el reajuste con todo el histórico maduro y la selección económica del umbral de la sección 4. Informar el cambio adicional respecto al paso 2. Comparar el panel archivado con LightGBM oficial sobre idénticas fechas.
4. Repetir con espera común de 36 meses, costes de 10 y 25 puntos básicos, y efectivo al 2 % anual como supuesto de sensibilidad. Si hay un histórico ajustado de SPY verificable, medir por separado el efecto de reinvertir dividendos. Mantener las señales congeladas.
5. Desglosar por 1995–1999, 2000–2004, 2005–2009, 2010–2014, 2015–2019 y el tramo final. Recalcular la ventaja excluyendo por separado las aportaciones de 1998–2002 y 2005–2008 en ambas carteras. Informar del solapamiento de etiquetas y de la concentración de ganancias. Evitar tratar meses consecutivos como crisis independientes.

**Decisión propuesta.** Mantener DCA como referencia. Considerar prometedor el procedimiento si mejora la XIRR frente a DCA, conserva ventaja con 10 puntos básicos de coste por compra y sigue siendo favorable al excluir por separado cada episodio. Si la evidencia se concentra en un único episodio, clasificar el resultado como inconcluso. Documentar la capacidad predictiva por separado. Todo este histórico ya ha intervenido en investigación previa. La confirmación requiere registrar señales futuras con las reglas congeladas.

## 6. Implementación y entregables

| Fase | Trabajo completado | Criterio de aceptación |
|---|---|---|
| 1 · Calendario | Crear `models/src/nested_walk_forward.py` y pruebas de fechas | Reproducir los cortes, recuentos y primeros años elegibles de la sección 2 |
| 2 · Piloto | Ejecutar 36 meses con el panel archivado y los 82 candidatos | Verificar manualmente enero de 1995, 2003 y 2005, incluidos los motivos de DCA |
| 3 · Búsqueda | Crear `scripts/run_nested_walk_forward.py` y ampliar al panel híbrido | Cubrir los 216 grupos y los seis horizontes sin saltos ni doble conteo de selectores |
| 4 · Auditoría | Crear `tests/test_nested_walk_forward.py` y `scripts/report_nested_walk_forward.py` | Reconstruir selecciones, alertas, compras y métricas a partir de los registros |
| 5 · Informe | Exportar Markdown, CSV y Excel filtrable | Mostrar ganadores por año, alternativas, periodos con DCA, estabilidad y atribución por episodio |

Reutilizar [la cuadrícula y las políticas de variables](scripts/compare_full_grid.py), [la simulación de carteras](scripts/compare_signal_strategies.py) y [los controles de datos archivados](scripts/run_reference_backtest.py). Mantener intactos el backtest oficial y las ejecuciones anteriores.

Guardar cada ejecución en `models/backtest/nested/<id_ejecucion>/`. Incluir manifiesto con versión de código, huellas de los datos, parámetros, semillas, calendario y supuestos. Guardar predicciones por candidato y origen una sola vez. Reutilizarlas en años posteriores solo si coincide la receta completa. Separar las predicciones de las etiquetas y resultados futuros durante la selección.

### Ejecución registrada

Directorio de la primera ejecución: `models/backtest/nested/annual-1995-2020-v1/`. La infraestructura nueva comparte el corte temporal de `models/src/walk_forward.py`, las seis familias y el criterio de selección de `scripts/compare_ensembles.py`, la cuadrícula de `scripts/compare_full_grid.py` y el simulador contable original. Cada checkpoint conserva la matriz mensual de probabilidades por candidato, el estado del ajuste y, para XGBoost, el número de árboles decidido. La cuadrícula histórica conserva los umbrales de validación F1 y se reutiliza sin volver a entrenar los 34 años ya disponibles; cuando un nuevo ensemble histórico precisa valores de validación de un miembro que no era el ganador antiguo, se recupera su ajuste y se comprueba la coincidencia de las probabilidades OOS originales.

El ranking descriptivo de identidades fijas conserva AP₀ bruto y AP₀ con el respaldo operativo, criterio Brier, XIRR y sensibilidad por episodio. La receta histórica tiene su propio ranking con los cortes F1 originales. Los procedimientos de selección anual de ambas recetas se evalúan en el mismo calendario sin modificar la regla al observar sus resultados. El fichero de sensibilidad incluye SPY ajustado de `../outputs/backtest-historico-2026-11-21/inputs/spy_adjusted.csv`, cuya huella y calendario diario coinciden con la referencia local. Las señales quedan congeladas para esa sensibilidad.

Reproducción desde PowerShell, en la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_nested_walk_forward --workers 8
.\.venv\Scripts\python.exe -m scripts.report_nested_walk_forward --panel archive --only 36
foreach ($h in 6,12,24,36,48,60) {
    .\.venv\Scripts\python.exe -m scripts.report_nested_walk_forward --panel hybrid --only $h
}
.\.venv\Scripts\python.exe -m scripts.report_nested_walk_forward --merge-completed
.\.venv\Scripts\python.exe -m pytest tests/test_nested_walk_forward.py tests/test_full_grid.py tests/test_ensembles.py tests/test_walk_forward.py tests/test_reference_backtest.py -q
```

En el piloto archivado se comprobaron manualmente los orígenes de enero de 1995 (120 etiquetas internas vencidas, 2 de clase 0, respaldo DCA), enero de 2003 (216 y 17) y enero de 2005 (240 y 37). El primer ajuste de la variante de 1972 contiene 84 etiquetas maduras y solo desempleo elegible. No se han cambiado los criterios de selección tras observar estas comprobaciones.

### Resultado de la ejecución

- 228 grupos completados (216 híbridos y 12 archivados), 62.238 evaluaciones nuevas candidato-origen con la receta de entrenamiento maduro y 7.380 candidato-origen para completar 2000–2004 con la receta histórica. Se reutilizaron 50.184 candidato-origen históricos de 1982–1999 y 2005–2020.
- 3.116 entradas en el ranking individual, 155.232 puntuaciones internas de selección, 740 decisiones anuales reconstruidas y 8.880 señales mensuales verificadas de los selectores dinámicos. Se comprobaron los 228 checkpoints mediante reanudación, con las huellas SHA-256 intactas. Pasaron 56 pruebas de calendario, ajuste, selección y contabilidad.
- La referencia común DCA obtiene 445,9907 % de ROI y 8,7495 % de XIRR. Ninguno de los 28 procedimientos anuales cumple simultáneamente la mejora base, el coste y las dos exclusiones de episodios. El líder predictivo por AP₀/prevalencia es el selector de candidatos individuales a 12 meses con ajuste completo (AP₀ 0,3413, lift 1,5658); su regla económica mantiene DCA. El líder económico anual descriptivo es el selector completo histórico a seis meses (+0,00014 pp de XIRR); pierde 0,00966 pp al excluir 2005–2008 y 0,00077 pp con SPY ajustado.
- El líder individual por AP₀ bruto y lift es Extra Trees a 60 meses, receta histórica, variables amplias, sobremuestreo, profundidad 4 y mínimo por hoja 16 (AP₀ 0,7229; lift 2,7176; +0,0140 pp de XIRR). Dentro de la receta de ajuste completo, LightGBM a 36 meses con las cinco variables originales, ROS, siete hojas y tasa 0,025 tiene el mayor lift bruto (2,5068).
- El mayor incremento individual de XIRR es +0,0761 pp para LightGBM histórico a 48 meses, `selected8` y ROS, que pierde 0,0128 pp al excluir 2005–2008. Entre las 50 identidades fijas que cumplen el filtro económico descriptivo (49 históricas y una del ajuste completo), el líder por XIRR es Random Forest histórico a 60 meses, variables amplias, sin ROS, profundidad 4 y mínimo por hoja 8 (+0,0686 pp). Con SPY ajustado, las ventajas de este Random Forest y del líder Extra Trees se reducen a −0,0022 y −0,0126 pp, respectivamente. El informe incluye carteras, bloques y todas las sensibilidades de los líderes descriptivos. Estas identidades se identifican después de observar todas las predicciones externas y requieren confirmación prospectiva.
- A 36 meses, el piloto archivado iniciado en 1982 obtiene AP₀ 0,2453 y −0,0174 pp de XIRR en el calendario común. Iniciar en 1972 obtiene AP₀ 0,2659 y mantiene DCA. Solo hay dos intervalos adversos no solapados en 1995–2020, y uno desde la activación del piloto original.

La referencia económica se mantiene en DCA conforme al criterio prospectivo del plan. Los resultados individuales son rankings descriptivos, y el histórico revisado del panel híbrido limita la generalización. La siguiente validación de una receta seleccionada requiere registrar sus señales futuras.

### Pruebas obligatorias

- [x] Alterar precios y etiquetas posteriores a un origen deja intacta la selección de ese enero. Alterar datos posteriores a una señal deja intacta su predicción.
- [x] Ninguna etiqueta alcanza o supera el inicio del bloque para el que se usa. La parada temprana respeta su propia purga. La selección económica solo ve operaciones ya ejecutables.
- [x] El año externo aporta exactamente 12 señales únicas por horizonte y panel. Los años de respaldo se conservan y se identifican.
- [x] Al desactivar todas las alertas, el patrimonio diario coincide con DCA. Los tres ROI de control se reproducen con tolerancia de 0,0001 puntos porcentuales.
- [x] La ejecución reanudada reproduce los mismos resultados que la ejecución desde cero. El informe reconstruye el ganador de cada año sin usar métricas externas.
- [ ] Antes de recoger señales nuevas, congelar una única receta, fechar cada predicción y seguir el [protocolo prospectivo del proyecto](docs/experiments/reference-robustness.md#prospective-validation-protocol).

## 7. Extensión exploratoria de las reglas de inversión

Se conserva la evaluación original. Esta extensión estudia un cambio de política sobre un histórico ya conocido y no sustituye el resultado del bucle externo. Se reutilizan las probabilidades mensuales guardadas y las decisiones de los 28 selectores anuales. No se repite el entrenamiento ni se cambia el modelo elegido en cada enero.

- Referencia de aportaciones con reserva en `scripts/report_fixed_class2_history.py`. Con una alerta si p₀ > 0,5, una aportación de 100 al mes y compras de hasta 200 en los meses favorables, 111 de las 3.116 identidades superan al DCA desde 1962.
- Nueva comparación en `scripts/compare_portfolio_policies.py`. Ante la misma alerta se prueba vender toda la cartera, mantener el 50 % en bolsa o vender solo cuando el índice también cierra por debajo de la media de los diez últimos cierres mensuales. Al cesar la condición de reducción se vuelve al 100 %. Se incluye la media sola como control. La orden se ejecuta en el cierre de la primera sesión posterior. No hay préstamos, impuestos ni remuneración del efectivo.
- Prueba larga de 708 aportaciones de 100, señales hasta diciembre de 2020, inversión plena desde febrero de 2021 y valoración el 2 de enero de 2026. Se usa DCA hasta la primera señal disponible en 1972 o 1982. Sobre el índice sin dividendos ni costes, baten al DCA 101 identidades con salida total, 123 con exposición del 50 % y 492 con doble señal. El mejor resultado descriptivo es la regresión logística L2 a 36 meses, C = 100, variables ampliadas, ajuste completo y sin sobremuestreo. Su ROI es 7.032,00 % frente al 3.297,89 % del DCA.
- Prueba de selección previa. Para cada regla se elige la identidad con más patrimonio a cierre de 1994, con aportaciones desde enero de 1982 hasta noviembre de 1994, índice de precios y 10 pb por operación. La selección solo usa valoraciones realizadas a esa fecha. Se mantienen las identidades desde 1995. En SPY ajustado con 10 pb por compra o venta, dos empatan con DCA al no dar alertas y una pierde 227,12 puntos de ROI. Las comparaciones de ROI se hacen dentro de cada calendario y activo.
- En las 84 combinaciones de selector y regla desde 1995, 14 superan al DCA. En 12 desaparece la ventaja al repetir el cálculo sin su salida más favorable. Las dos restantes comparten señal y solo tienen dos periodos de reducción. Los dos líderes empatados a 36 meses obtienen 951,76 % frente al 689,62 % de DCA. Sin la salida de enero de 2008 a julio de 2009, quedan 10,47 puntos por debajo. La concentración y la selección retrospectiva impiden considerar confirmada una ventaja futura.

Para reproducir la extensión desde la raíz, con la ejecución anidada ya completa, ejecutar `python -m scripts.report_fixed_class2_history` si faltan las señales naturales y después `python -m scripts.compare_portfolio_policies`. Las tablas, los episodios, las curvas, la auditoría con el simulador diario y las huellas de las entradas están en `models/backtest/nested/portfolio-policies-1962-2020-v1/`. La prueba de retirar una salida mantiene todas las aportaciones y el resto de las señales. Sus efectos individuales no son aditivos. Las variantes de 1995 con años de señal neutralizados fuerzan inversión plena en esos meses y se distinguen de las exclusiones de aportaciones de la evaluación original.
