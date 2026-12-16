# SC2-M · Detección de «Nexa» inicial con activaciones congeladas

## Protocolo propuesto el 16 de diciembre de 2026

Prerregistro anterior al ajuste. Sólo las 1.548 señales sintéticas del
inventario de [contraste](WAKE_CONTRAST.md), en orden de voz, enunciado
y perfil. No usar bancos externos, frases de validación, reservas, trazas
domésticas ni puntuaciones previas para seleccionar parámetros. La pregunta
es si las representaciones del FastConformer español permiten distinguir
el vocativo de nombres parecidos y menciones posteriores.

### Interfaz y representación

`adapt_name.fit(features, valid, tracks)` devuelve un modelo en memoria y
un informe agregado. La entrada de entrenamiento es NumPy float32 finita
de forma 1548 × 3 × 20 × 512. Las capas son 7, 12 y 16, numeradas desde
cero. Cada paso abarca 80 ms y el ancla de VAD independiente del texto
ocupa el índice 5. El vector booleano `valid` indica si se localizó el
inicio. Una señal inválida debe tener activaciones nulas. Sólo el rol
`initial` es positivo, incluso si lo sigue una negación. `rival`,
`isolated`, `mention` y `ambient` son controles distintos.

`model.predict(features, valid)` recibe una o más ventanas y devuelve un
vector float64 de márgenes finitos. Un margen estrictamente positivo
indica cruce. En ausencia de inicio devuelve −1. No recibe anotación de
inicio, identidad de voz, posición en el banco, texto ni otras etiquetas.
El ejecutor debe garantizar la causalidad del extractor y el origen de las
ventanas. El modelo no observa audio fuera de esas activaciones. La red
puede haber utilizado contexto de toda la ventana para una capa interior.

1. Usar estas cuatro recetas, en orden fijo de desempate. Una por capa
   (`layer_7`, `layer_12`, `layer_16`) y una con las tres (`joint`).
   Calcular en float64. Dividir cada cuadro de cada capa por su norma L2,
   con divisor mínimo 1e−12. Promediar por separado los intervalos
   semiabiertos [3,7), [5,9), [7,11), [9,13), [11,15) y [3,15).
   Normalizar cada promedio del mismo modo. Concatenar por capa y tiempo
   y dividir por la raíz del número de promedios concatenados. Es una
   transformación fija e independiente para cada señal.
2. Ajustar una regresión lineal de cresta con intercepto libre, etiquetas
   +1 y −1. Minimizar la suma ponderada de errores cuadrados más
   `0,1 × ||w||²`. Excluir las filas inválidas del ajuste. Los pesos suman
   el número de filas válidas. Repartir la mitad del peso entre positivos
   y la otra mitad entre los cuatro controles en proporción 3, 1, 1, 1
   respectivamente, con el mismo peso para cada fila del mismo rol.
   Repartir sólo entre roles presentes. Exigir positivos y rivales válidos
   en cada ajuste. Usar la solución dual del núcleo lineal con penalización
   diagonal `0,1 / peso`. Sólo se conservan los coeficientes lineales de
   la receta elegida, el intercepto y un corte escalar. Redondear los
   puntajes brutos a diez decimales antes de restar el corte en todas
   las fases. Los empates no cruzan.
3. En calibración, por cada voz y cada rol negativo con n inicios válidos,
   ordenar los puntajes de mayor a menor y tomar el de índice
   `floor(n / 100)` desde cero. El máximo de estos límites es el corte
   mínimo compatible con hasta 1 % de cruces entre los válidos de cada
   subgrupo presente. Una celda sin inicio válido no estima ese riesgo.
   Elegir la receta con más positivos recuperados, luego más aciertos en
   la peor voz, menos cruces negativos, menos coeficientes y por último
   el orden fijado. Los denominadores positivos por voz son iguales e
   incluyen los fallos de inicio. Es un objetivo interno de calibración.

### Exclusión simultánea de voces y plantillas

Agrupar las 32 continuaciones por su índice módulo cuatro. Cada grupo
mantiene ambos estilos de puntuación, Nexa y el rival emparejado, las tres
condiciones y todas las voces. Para los otros roles usar el índice del
enunciado dentro del rol módulo cuatro. Se excluyen plantillas completas.
Los mismos fonemas y nombres rivales pueden figurar en otros contextos.

- En cada uno de los doce pliegues externos, probar la intersección de una
  voz y un grupo de plantillas (129 señales). Para entrenamiento y selección
  usar sólo las dos voces restantes **y** los otros tres grupos (774).
  Las señales que compartan uno de los dos atributos con la prueba se
  excluyen de ambas partes del ajuste de ese pliegue.
- Dentro de esas 774 señales, seis pliegues aportan cada uno 129 puntajes
  de calibración. Cada modelo interno se ajusta con una sola voz y dos
  grupos de plantillas (258) y predice el grupo apartado de la otra voz.
  Así ningún puntaje de calibración procede de un ajuste con su voz o
  plantilla. La selección y los umbrales del pliegue externo tampoco ven
  datos de su prueba. Reajustar en las 774 filas y medir una vez en las
  129 excluidas. Las cantidades anteriores incluyen los inicios ausentes.
- Reunir las predicciones externas sin duplicar señales. Para el modelo
  final usar los puntajes brutos externos de cada receta, aún sin aplicar
  ningún corte, como calibración de las 1.548 filas. Elegir y reajustar con
  todo el conjunto válido. La estimación anidada evalúa el procedimiento
  al pasar de una a dos voces de ajuste. Transferir el corte de dos a tres
  para el modelo final puede cambiar tanto la sensibilidad como el riesgo.

### Informe y límites

`recipe` fija parámetros y huella del inventario. `oof` informa los
resultados anidados conjuntos y por receta, con las elecciones de cada
pliegue. `calibration` y `selection` describen la calibración y elección
finales. `training` muestra el resultado aparente sobre el propio ajuste.
`model` contiene la huella SHA-256 y el número de coeficientes escalares.
Separar por voz y rol los cruces sobre todas las señales y sobre las de
inicio válido. Contar explícitamente los positivos perdidos por falta de
inicio. No persistir pesos, vectores, señales ni márgenes individuales.

Usar NumPy en CPU con dos hilos y el mismo entorno en las repeticiones.
La paridad numérica entre bibliotecas distintas requiere su propia prueba.
Los perfiles derivados de una misma síntesis no son muestras independientes.
Ni los aciertos de ajuste ni la calibración certifican el funcionamiento
en la casa. Este ensayo no autoriza acciones, despliegue ni promoción.
