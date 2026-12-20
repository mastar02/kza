# WLA6 · Efecto del recorte sobre dos adaptaciones de Turbo

## Protocolo previo del 20 de diciembre de 2026 UTC

La hipótesis es que mejorar el reconocimiento de una frase ya entregada
puede no ayudar con el primer tramo que realmente llega a tiempo. También
se quiere saber si las adaptaciones inventan un destinatario o pierden una
negación. La prueba es descriptiva y pareada. No se ajustan parámetros ni
se entrena con estos resultados.

Sólo se admite material sintético de los dos inventarios sellados. Sin
red, sin panel, grabaciones domésticas, respuestas, acciones ni cambios de
permisos. Nada de esta prueba autoriza producción. Las rutas de trabajo
son privadas y externas a Git. No publicar muestras, matrices, hipótesis
individuales, fichas de hablantes ni pesos.

## Entradas y separación

* Mantener las 1.204 filas de BA1 y las 240 programadas de VD54. Contar
  aparte las cuatro sin onda. Las seis cohortes de comparación son cada
  banco por tres vistas. No se mezclan los denominadores.
* Por fila, en este orden, conservar la entrega nativa si la hubo y el
  primer tramo de voz de los perfiles corto y pausa. No se elige el mejor
  tramo con la respuesta conocida. Los intervalos de voz pueden tener o
  no cierre. Las entregas nativas no reciben un cierre inferido.
  Mantener los límites en muestras y el orden de origen. No agregar
  silencio, ganancia, vocabulario ni texto anterior.
* Verificar los inventarios y planes originales antes de usar los cortes.
  Deducir las claves de los bytes mono de 16 kHz FP32 y deduplicar sólo
  el cómputo. Los totales por fila retienen todas las repeticiones.
* Informar por banco los solapamientos de onda, intervalo y texto
  normalizado con el ajuste, las voces sintéticas y modelos compartidos.
  Mantener la separación de referencia, variantes y controles de cada
  banco. Presentar por separado la partición reservada cuando exista y
  los casos sin coincidencia de onda, recorte ni texto con WLA2.
  Modelos, voces y familias de guion pueden repetirse. No presentar estas
  observaciones como validación independiente en una casa.

## Lectura ciega al objetivo

* Reutilizar la señal de entrada FP32 sin modificar y la matriz FP16 de
  [WLA1](WHISPER_TRANSFER.md), una por clave. Registrar el origen del
  código, las versiones, el modelo, los tiempos, la memoria y los
  controles de temperatura, uso y capacidad de la GPU. Volver a leer y
  verificar cada matriz y la tabla completa antes de decodificar.
* Usar las dos adaptaciones congeladas de
  [WLA3](WHISPER_LATERAL.md), con sus huellas originales de entrenamiento
  y el mismo estado base. La base de esta prueba es el decodificador
  voraz BF16 sin adaptación. El adaptador y los puntajes de salida usan
  FP32. Difiere de Faster Whisper de producción.
  No comparar sus tiempos como si fuese el mismo despliegue.
* Decodificar las claves únicas en ambos sentidos con los tres brazos
  base, WLA1 y WLA2, invirtiendo también los brazos a la vuelta.
  Mantener CPU, cuatro hilos, lote de uno, 48 tokens y la receta anterior.
  El lector recibe matrices y adaptadores, sin corpus, división, resultado
  esperado ni textos de referencia. Medir carga, coste de proceso,
  memoria, tiempos de generación y desacuerdos de tokens, texto y parada.
  Las diferencias de orden y los límites de tokens impiden promover un
  lector. Una lectura que alcanza el límite no obtiene crédito.
* Guardar el libro canónico de tokens y tiempos con sus huellas. La
  verificación sin inferencia vuelve a comprobar entradas, pesos, ambas
  direcciones, índices y métricas. No equivale a un nuevo experimento.

## Contrastes fijados antes de abrir el libro

1. Por banco, vista, brazo y dirección, contrastar exactitud de frase y
   WER con el guion completo para los pedidos. Separar los resultados
   sobre recortes presentes y sobre todos los programados. Informar
   faltantes, vacíos y truncados. Un recorte ausente sólo puede contar
   como omisión en el denominador total. Conservar fallos y ganancias
   frente al brazo base y al cambiar de corto a pausa.
2. Comparar nombre y propuesta interpretada con el mismo binario aislado
   de enrutamiento en Rust. Usar el texto original completo cuando el
   lector terminó. Distinguir sólo nombre, intención específica aceptada
   y cambios. No confundir esto con la autorización de una acción.
   Puntuar destino y valor sólo donde el contrato de la referencia los
   especifique. Informar por separado los apagados literales de luz, las
   variantes y los casos omitidos por el sistema original cuando exista
   referencia.
3. Separar los controles de los pedidos. Contar cambios propuestos,
   propuestas con nombre y cambios con pérdida de marcadores de cautela
   cuando puedan medirse. Contrastar pérdidas y ganancias sobre las
   mismas filas. Exponer los cortes sin cierre aparte. Una mejora de
   exactitud no compensa una activación accidental. No extrapolar por
   hora de uso en el hogar.

## Aclaración previa a la inferencia

El 20 de diciembre se corrigió la descripción de la precisión de la
base después de verificar el código de WLA1. La receta congelada, las
entradas y los criterios de evaluación permanecen iguales.

## Reproducción

Desde el commit limpio del ensayo, con los entornos locales de WLA3 y
los activos originales verificados, usar el siguiente orden. El directorio
`$L` es privado y las operaciones de escritura son de una sola creación.
La extracción requiere el turno exclusivo en GPU 0. La verificación y la
lectura usan CPU. Registrar los valores impresos de `ENC` y `READ`
independientemente antes de repetir la verificación.

```sh
python -m whisper_edges_cache "$L" inventory
python -m whisper_edges_cache "$L" encode
python -m whisper_edges_cache "$L" verify --seal "$ENC"
python -m whisper_edges_run "$L" "$ENC"
python -m whisper_edges_run "$L" "$ENC" --verify "$READ"
```
