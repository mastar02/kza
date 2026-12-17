# LP5 — Margen anterior en una primaria sintética

Estado propuesto. Base `6fa55c51022861f74fa80511db1fea226e8ce488`. FJ1 ya
mostró ocho inicios posteriores a la marca entre 142 variantes, incluso
tres con acción correcta. La marca de inicio de la síntesis y el primer
cuadro que Silero reconoce como voz pueden diferir. Pregunta única:
¿conserva el transcriptor una sílaba adicional si recibe hasta 320 ms
reales de la historia ya disponible antes de una voz sostenida?

## Contraste fijado antes de ejecutar

Mismo binario con `voice-lab`, mismos modelos y señales sintéticas de FJ1,
sin visitas ni dispositivos reales. A por defecto. B sólo por instancia
con `RoomPipeline::with_lab_late_prefix()`. Sin selector ambiental, nuevos
permisos ni cambio del contrato. Comparar todos los pares en ambos órdenes.
No elegir señales, salas, voces, verbos o umbrales a partir de B.

1. Conservar la frontera original de `runtime.rs:1034–1099` y sus usos en
   2795–2911, en particular la ventana de 15 para el endpoint. Exigir los
   24 cuadros anteriores a W0 completos, consecutivos y con procedencia
   válida. Si la base ya retiene otra longitud que 15 o 20, abstenerse.
2. El primer cuadro de voz del prefijo retenido debe estar en sus cuatro
   primeros cuadros e iniciar al menos tres consecutivos con VAD ≥ 0,50 y
   RMS ≥ 0,006. Toda la historia anterior a ese inicio debe tener
   VAD en [0, 0,20) y RMS en (0, 0,004]. Única excepción, con idéntico
   VAD, un cuadro de enlace de RMS en (0,004, 0,006) inmediatamente antes
   de ese inicio. Un enlace aislado, dos enlaces, voz anterior, cero
   digital o evidencia desconocida invalidan el margen. Tomar los cuatro
   cuadros inmediatamente anteriores a la frontera original, sin
   rellenar. Así se retienen 19 o 24, sin salir del anillo.
3. Requerir índices sucesivos, llegada observada, cotas positivas y relojes
   compatibles según `AmbientStamp` y `Recording`, incluso en W0 y el
   cuerpo. Admitir la cota común de un lote. Descartar ante salto de
   captura, cambio de generación, reproducción, eco, interrupción,
   continuación, reserva, provisional, secundaria pendiente o entrega
   disputada. Conservar los vetos de `prefix_guard.rs` en la frontera
   original y examinar también la extendida. No ampliar una marca de corte
   previa ni una deuda sobrevenida de `runtime/onset_debt.rs`.
4. Sólo una primaria ordinaria ganadora, sola, inequívoca y sin padre
   puede recibir el margen, tras la elección y la marca de deuda. Mantener
   audio, VAD, deuda, tiempos y cómputos originales de decisión, arbitraje,
   cola y seguimiento. La extensión sólo afecta el PCM para transcripción
   y la contabilidad del propio prefijo. Excluirla del RMS de decisión,
   conservar el fin y la hora del disparo, llevar la cota de inicio al
   primer cuadro real e incluir los aportes de canales, si los había,
   sin recuperar mediciones revocadas o incompletas. Ante duda queda A.

## Criterios y límites

Contar sobre 142 variantes, por brazo y por pares, detecciones, entregas,
tipo, sala, cortes marcados, longitud añadida, inicio y fin en muestras,
cobertura íntegra, lecturas y decisión simulada. Separar las ocho pérdidas
iniciales, los casos ya cubiertos, fondos y perfiles débiles y los
controles. Declarar ausencias y variación entre repeticiones, sin
imputar aciertos a señales que no llegan. Un rescate exige cobertura
nueva con el mismo fin. Una acción ya correcta no es un acierto nuevo.

Descartar si no hay rescate repetible o aparece una regresión, pérdida de
cobertura, activación de control, doble entrega, cambio de elección,
ocultación de corte o exposición de contexto ajeno. Comprobar por separado
VAD, niveles y relojes inválidos, otra sílaba, continuidad y mando sin
opt-in. El ensayo no prueba que un tramo tenue carezca de palabras.
El modo de visitas pertenece a Brain y no se observa en este punto. La
exclusión de visitas es una precondición del montaje sintético. Queda
fuera de uso en una instalación, aun si el contraste fuera favorable.
