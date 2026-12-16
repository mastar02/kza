# BA5-P · Grupos y ajustes directos en la proyección de P12

**Protocolo experimental del 16 de diciembre de 2026.** Se registra antes
de programar el selector y de puntuarlo. Solo se estudian turnos sintéticos
con dispositivos simulados. Ningún resultado autoriza producción, modifica
permisos ni permite ejecutar acciones.

## Hipótesis y población

En [BA4-P](BRIDGE_PREFLIGHT.md) se habrían publicado 11 de 117 aportes
y ningún control adicional. Persistieron pérdidas de aciertos de P12.
Un ejemplo ya observado en ajuste fue «Nexa prende el escritorio.».
¿Una regla literal que también reconozca los grupos y dos ajustes de luz
conserva todos los aciertos de la vía secundaria sin nuevas publicaciones
de controles?

Se conservan los 1.204 WAV de BA4-P, las 312 publicaciones ordinarias y
los mismos 117 aportes (35 acciones, 22 consultas y 60 controles), con los
mismos recibos BA1, pruebas de BA2 e insumos fijados de BA3-R. La primera
reserva ya se estudió en trabajos anteriores. No se consultan sus frases
para definir esta regla. La reserva ciega permanece cerrada.

## Regla única

Primero conservar sin cambios cada resultado literal de BA4-P. Solo ante
un descarte se permiten las formas que siguen. Se usa la misma envoltura
de las órdenes de conmutación de BA4-P. Exigir «Nexa» al principio, una
coma opcional y espacio. Ignorar mayúsculas y espacios ASCII repetidos o
exteriores. Tras el nombre, exigir la fórmula completa sin puntuación,
con un punto o admiración final o entre signos de admiración pareados.

- Aplicar exactamente los verbos de conmutación de BA4-P, incluidas sus
  formas con pronombre y tildes omitidas, a «el escritorio», «el living»,
  «el hall» o «la cocina». Asignar `room_on` o `room_off` según el verbo.
  El [contrato de grupo](../../docs/runbooks/2026-12-13-confiabilidad-voz-y-casa.md#luz-de-la-sala-y-conjunto-con-cosmos)
  distingue «el escritorio» de «la luz del escritorio». El ensayo solo
  comprueba la categoría y los recibos simulados ya disponibles.
- Asignar `yellow` solo a «poné la luz amarilla» o «poné la luz en amarilla».
- Asignar `forty` solo a «poné la luz al 40 por ciento», «poné la luz al
  cuarenta por ciento» o «poné la luz al 40 %». El signo de porcentaje
  requiere un espacio. En ambos ajustes se admite «pone» sin tilde.

Descartar el resto, incluidos destinos añadidos a estos ajustes, citas,
preguntas de efecto, negaciones, órdenes compuestas, correcciones y
variantes del nombre. No inferir una orden si se perdió parte del texto.

## Cálculo y condiciones de descarte

Recalcular BA4-P desde su inventario fijado y volver a leer los recortes
subordinados por SHA. Para ambas reglas congelar en el mismo orden la
firma y la categoría de cada aporte antes de cargar referencias o recibos.
El único argumento de cada selector es `shadow`. No hay votos, comparación
semántica, pistas de sala, Turbo, WAV ni inferencia adicional en la selección.
Validar después todos los insumos de BA3-R y ejecutar el mismo
`bridge_preflight_score.report` para cada regla.

Conservar los informes completos de ambos brazos, con las exposiciones
internas de controles aunque se descarte su publicación. Por banco y en
total comparar publicaciones, controles y aciertos por perfil, sin sumar
perfiles. Contar recuperaciones frente a BA4-P y pérdidas frente a P12
sobre los mismos identificadores. Exigir idéntico inventario y todas las
categorías y aciertos ya conservados por BA4-P. Cualquier incoherencia o
deriva invalida el cálculo entero.

Se aplican los mismos vetos de BA4-P. Basta un control nuevo publicado,
una interacción con un control conservado, una pérdida frente a P12,
una discrepancia de categoría o un riesgo BA2 (incluida una llamada al
modelo) para descartar el paso a ensayo nativo. Exigir también ganancia
frente a la vía ordinaria en ajuste y primera reserva para cada perfil.
El criterio independiente de cero verificaciones internas nuevas de
controles sigue incumplido. El ensayo no estima resultados en una casa,
tiempos de entrega ni competencia de micrófonos. No se cambiará la regla
según los resultados.

## Reproducción

Desde un checkout limpio en el mismo directorio externo de datos de BA4-P,
generar un informe nuevo y verificarlo con la huella impresa.

```sh
python -B tests-v2/voice_lab/bridge_formulas.py "$ROOT" ba5p-run1
python -B tests-v2/voice_lab/bridge_formulas.py "$ROOT" ba5p-run1 --verify "$SHA"
```

Registrar revisión, protocolo, código y huellas de insumos. Excluir textos,
muestras y rutas privadas. Verificar de nuevo la selección, datos y versión
antes de publicar sin reemplazar archivos. La verificación debe reproducir
cada byte en el mismo commit.
