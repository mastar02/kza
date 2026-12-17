# WLA4 · Contraste del adaptador con entrada silenciosa

## Protocolo del 17 de diciembre de 2026 UTC

Estado propuesto para un experimento sintético. No habilita este lector
en producción. [WLA2](WHISPER_CONTRAST.md) aumenta los aciertos de
apagado y también deja escapar controles. Se ensaya si restar el efecto
del adaptador sobre una entrada sin voz reduce esa exposición, conservando
alguna ganancia. No se buscan pesos, coeficientes ni puntos de corte.

## Inventario y comparabilidad

Se reutilizan los 521 intervalos publicados del banco sintético BA15,
conservando las 1.152 ondas y los tres brazos de [WLA3](WHISPER_LATERAL.md)
en la evaluación. Es una exploración sobre casos ya vistos. No se admite
como validación independiente. El productor de WLA3 fue
`851ce79a082b3d44c1ff298d71a9d1311a9e8c25`. Se fijan los siguientes SHA-256.

| Entrada | Sello |
| --- | --- |
| Matrices FP16 H | `9c3746d787af26230a96b0b2b58db70b02fc928f3ad9980fbe507638a677e5a9` |
| Lecturas originales | `b4a9c232ca969eaedfe01a8f99ba1788e7644c8c4b93d1f71f3f29939fe1d758` |
| Comparación original | `1c2a6ffaa21a07f03d03fa5c5b8a0fe3e85926fb6c4c1744542478d632fa9d37` |
| Ajuste WLA2 | `89cdd388d2233784dca8f218b707c70aa3c06ce48459ffc506453a04613296ac` |

Antes de leer se cotejan el catálogo y las matrices de WLA3, los pesos
y el ajuste. Se generan dos veces las características de 16.000 ceros
F32 con el mismo codificador de Turbo y se exige igualdad binaria de
las matrices S resultantes. Se guarda una copia de la **matriz
sintética** fuera de Git. El silencio de un segundo y los H de duración
variable usan relleno de mel según su longitud. La diferencia incluye
duración y relleno, además del efecto del contenido. No identifica
una probabilidad lingüística pura.

## Prueba emparejada

En CPU BF16 y de a una onda, ejecutar los tres lectores en orden
directo y luego invertir tanto ondas como lectores.

1. **Base** sin el adaptador.
2. **WLA2** con el ajuste sellado.
3. **Residual** con tres estados de atención independientes. Para cada
   prefijo común, en FP32 calcular
   `z₂(H) − (z₂(S) − z₀(S))`, con subíndices 2 y 0 para el lector
   ajustado y el original. Comprobar finitud antes de suprimir tokens.
   Si los dos primeros vectores son idénticos devolver el tercero y si
   coinciden los dos últimos devolver el primero. Verificar las dos
   identidades también durante la generación. Aplicar las supresiones
   y el desempate de WLA3 y alimentar el mismo token a los tres
   estados hasta el fin o 48 pasos.

El lector sólo recibe matrices, estado del modelo y modo. Exigir paridad
token a token de los dos primeros lectores con las pasadas de WLA3.
Informar latencia p50, p95 y p99 de pared y CPU por lector, coste de
carga, tiempo total y máximo de memoria residente. Medir por separado
el codificador y la generación. Comparar los resultados del recorrido
inverso y conservar los desacuerdos. Ninguna consulta a la casa.

## Evaluación y descarte

Informar los tres resultados sin filtro y una proyección conservadora
frente al Turbo original. La proyección conserva Turbo salvo que las
cuatro lecturas tengan el nombre inicial literal, un imperativo de
WLA3 sin homófonos, el mismo objeto («la luz» o «el escritorio»), el
mismo sentido y la misma presencia de «por favor» al final. Sólo se
admiten la coma tras el nombre y énfasis o punto de cierre. Exigir
lecturas no vacías y terminadas donde haya token de fin. Si cambian las
palabras, tomar íntegro el residual. Nunca usar el tipo de caso, el
texto esperado, la identidad, la clase de recorte o los índices para
decidir el texto.

Mantener los vetos de [WLA3](WHISPER_LATERAL.md), por brazo y pasada,
incluidas pérdidas en ondas individuales aun si otras mejoran. Registrar
aparte los verbos de polaridad amplia, plurales y signos crudos de
pregunta y cita. Vetar también un nuevo riesgo ampliado, pérdida de
marcas de duda o cita, una lectura que convierte una forma de pago en
un apagado, retroceso de errores de palabra por pedido o modificación
sobre un fragmento incompleto. Se requiere ganancia neta tanto en
pedidos completos como en apagados literales en cada brazo, sin
pérdidas de aciertos, cambios de controles, inestabilidad o truncamiento.

Ni siquiera un resultado favorable bastaría sin probar transferencia
a otras voces, el contraste de pagos y correcciones, la ejecución
simulada y una reserva nueva. Quedan intactos el reconocimiento de la
casa, la admisión, los permisos, el idioma y el modelo de producción.
