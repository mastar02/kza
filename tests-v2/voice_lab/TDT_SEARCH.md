# TD1 · Búsqueda de alternativas en Parakeet TDT v3

## Diseño previo al contraste del 16 de diciembre de 2026 UTC

**Estado** `proposed`. Determinar si la elección voraz de una sola
pieza por paso está descartando parte del pedido de apagado. Cambiar una
sola etapa de la arquitectura en una copia de laboratorio. Mantener fijos
segmentación, canales, detector, Turbo, pesos, vocabulario, dispositivo,
hilos, estados iniciales y la duración elegida en cada nodo. No dar al
decodificador el texto, la intención, la sala ni la lectura de otro motor.

### Banco cerrado y referencia

Reutilizar el inventario de evaluación de [SPANISH_ADAPTER.md](SPANISH_ADAPTER.md)
de `05e09409` sin sus datos de entrenamiento. SHA-256 de los metadatos
`26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f`.
Entre las 1.144 ondas y 2.119 señales incluir todos los recortes de tipo
5 de ambas variantes en el orden original. Deducir sólo repeticiones del
mismo intervalo bajo el mismo índice. Mantener sus dos ocurrencias en las
métricas. No seleccionar por acuerdo, calidad ni por texto.

| Banco | cur | h90 | Índices diferentes |
| --- | ---: | ---: | ---: |
| KS2 | 25 | 87 | 110 |
| LQ1 | 37 | 110 | 137 |
| MA1 | 129 | 302 | 390 |

El recuento inicial usó sólo las filas, medidas y metadatos anteriores.
Los resultados previos de estos bancos son conocidos. Este contraste es
exploratorio. No acredita generalización ni precisión en la casa.

Cada señal conserva sus muestras originales de 16 kHz F32. Sumar 5.120
ceros en cada extremo sólo para el verificador. ONNX Runtime 1.32.0 en
CPU, un hilo intra e inter, NumPy 2.5.5, modelos FP32 de la instalación,
sin CUDA. Transcribir con la regla voraz de
[Parakeet](../../crates/nexa-audiod/src/hw/onnx/parakeet.rs),
incluido el estado recurrente anterior al último símbolo, avance mínimo
de uno al emitir blanco o la décima pieza sin salto y desempate por
índice menor. Exigir identidad literal con cada lectura histórica de
referencia. Un desacuerdo impide atribuir la diferencia al buscador.

### Única alternativa

Explorar en orden creciente de instante del codificador y luego por
cantidad de piezas consecutivas sin avance. En cada nivel retener los
tres mejores prefijos. Expandir las tres piezas con mayor puntuación de
cada nodo y el blanco si falta. Elegir la duración de mayor puntuación
entre cero y cuatro, igual que en la referencia. Puntuar cada paso con
la suma de los logaritmos de las probabilidades normalizadas por separado
de la pieza y la duración. Acumular en doble precisión y sin corrección
por longitud. Para la misma posición, cuenta y secuencia de piezas
mantener sólo la ruta de mayor puntuación. Desempatar por la secuencia
lexicográfica de índices menor. Al alcanzar o superar el final elegir el
mejor recorrido completo. No añadir contexto, lista de frases o coste
por palabra. Nunca condicionar la búsqueda al resultado esperado.

Ejecutar un solo codificador por intervalo y dos recorridos separados
del decodificador. Repetir con orden inverso de intervalos y de métodos.
Verificar coincidencia de señales, textos, decisiones de piezas y
duraciones, cantidades de consultas y versiones. Informar coste de
procesamiento por método sumando la parte compartida una vez y dar p50,
p95, p99, consumo de CPU y pico de memoria del proceso. La prueba usa
el adaptador Python y no mide el tiempo de servicio de Rust.

### Lectura de resultados

Comparar por banco y brazo sobre las publicaciones de tipo 5. Informar
por separado ondas con publicación y recortes. Contar WER en pedidos
completos con las reglas de Q17, aciertos literales de «Nexa, apagá la
luz», nombre inicial y coincidencias con Turbo. Examinar también los
controles y las señales parciales. Marcar apariciones nuevas del nombre
en controles sin invocación, pérdida de negaciones o inversión on/off,
incluidos imperativos de plural, y acuerdos nuevos con Turbo en controles.
Desglosar ganancias y pérdidas sin compensarlas. Cualquier alerta, pérdida
literal, falta de ganancia de WER en cada banco con pedidos completos o
falta de una mejora literal global descarta proponer el cambio de motor.
Las concordancias textuales no dan permiso de acción. Aun sin alertas se
exigirían ensayos de decisión, latencia y concurrencia. No modificar
producción ni conectar el evaluador a dispositivos reales.

Sólo material sintético con procedencia comprobada, inventarios y
resultados fuera del repositorio, sin salidas parciales aceptadas
como medición. Comprobar el cierre del inventario, pesos y código y la
repetición íntegra. La ejecución no incorpora material de la instalación
fuera de los modelos de reconocimiento.
