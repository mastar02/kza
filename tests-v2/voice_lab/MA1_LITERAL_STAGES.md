# BA12 · Etapas del apagado literal y su control fonético en MA1

## Prerregistro del 16 de diciembre de 2026 UTC

Estado `proposed`. Diagnóstico sintético retrospectivo, previo al análisis
de etapas. Ya se comunicaron 4/16 y 5/16, sin cambio al corregir el cerebro.
Esos números no seleccionan ondas ni ajustan el criterio. El objetivo es
localizar diferencias observables dentro del par 0 de MAC_TRANSFER. No
reconocer audio de nuevo, simular decisiones nuevas ni autorizar despliegues.

### Evidencia fija

- Usar los validadores de `8b8b0fc650d5220d2470abe69cff6370fb14f73d`.
  Reconstruir las 640 entradas de `ma1-bank-a`, captura `rc47ma1b1` y
  lecturas `ma1-rc47ma1r1` con los sellos de `ma1_report._fixture`.
  Comprobar manifiesto, inventario, intervalos, orden, caché, ambas lecturas
  Turbo y texto de sombra vinculado a cada publicación.
- Abrir sólo la simulación v4 `rc47ma1tr4`. Cerebro
  `b2981ee91717c6afd752ca6050ae1a81e4e15675`, SHA-256 de `output.pins`
  `108b1a8a85b6b9f25623599e75279c183325a702fcf99718bfce2d0468c176c7`.
  Verificar inventario, revisión, entrada y los recibos de las 24 condiciones
  con MA1-T y TR1. Son cuatro estados iniciales, tres respuestas del modelo
  simulado y los brazos `cur` y `h90`. Exigir igualdad de las evidencias
  compartidas por brazo y confrontar las etiquetas con los recibos.
  Analizar únicamente `on_off.silent`, luz encendida, Cosmos apagado,
  sin propuesta forzada. Nunca sumar las condiciones como repeticiones.
- Cruzar los mismos ID de onda entre brazos. Cada una de las cuatro voces
  sintéticas aporta un pedido de apagar la luz local y su control con
  verbo de pago por perfil (`normal`, `far`, `brisk`, `pause`). Exigir
  exactamente 16 y 16, con las etiquetas y los roles del par original.
  Comparar por voz ordinal y por perfil, también `normal` frente a `pause`
  en cada voz. MA1 sintetiza las partes de la pausa por separado y añade
  600 ms. No se conocen sus límites individuales en la mezcla. La pausa
  y el resto de condiciones no están aislados causalmente.

### Medidas cerradas

1. Aplicar BA10-L con la misma partición de ausencia de detección,
   detección sin selección y selección sin publicación. Informar cruces
   del primario y del secundario en f32, aumentos observados en H90 y
   descartes simultáneos. No identificar el disparador ni atribuir un
   motivo de rechazo a una falta de entrega.
2. La unidad es una onda. El único acierto de pedido es `first_full_hit`
   de TR1 en la publicación cero, necesariamente una transición. Registrar
   por separado la cobertura del intervalo anotado, la marca de habla
   previa, la disputa, la cola y el resultado. Distinguir recorte, efecto
   posterior que invalida el primer acierto, inventario de POST, destino,
   operación, confirmación, estado observado y cambios sin envío. Si no
   hubo envío, separar los vetos registrados, uso de lecturas y admisión
   sin efecto. Conservar motivo, ruta y filtro de la vía secundaria.
3. Comparar la primera lectura consumida con el pedido literal según
   BA10-L. Contar por separado la coincidencia con el control fonético
   completo usando la misma normalización de palabras. Informar lectura
   primaria y relectura disponibles y usadas, sombra entregada o ausente
   y desacuerdos. Una sombra disponible no demuestra que se haya
   verificado la orden. Distinguir falta de publicación, lectura sin usar
   y texto vacío. No imputar transcripción ni error léxico a una ausencia.
   Como desglose adicional fijado antes del código, distinguir también
   la frase completa con el imperativo plural de apagado. BA10-L no lo
   reconoce como verbo en su diccionario. Mantener su categoría heredada
   y nunca acreditar un acierto por esa forma de la transcripción.
4. En controles contar el mayor contacto en cualquier entrega, incluida
   una segunda que cambie el estado. Conservar alertas, envíos, intentos,
   efectos y transiciones en ambos grupos. Separar recuentos por onda
   de los totales de contactos. Emparejar etapas, indicios léxicos,
   ganancias y pérdidas por identidad antes de agregar. No elegir la mejor
   entrega ni imputar resultados a otros pedidos o a la casa real.

### Reproducción

Desde un checkout limpio con el historial del ensayo y una raíz de
laboratorio privada fuera de Git, ejecutar en dos procesos separados.

```sh
pin=$(python -B tests-v2/voice_lab/ma1_literal_stages.py "$L" ba12-rc47ma1s1) &&
python -B tests-v2/voice_lab/ma1_literal_stages.py "$L" ba12-rc47ma1s1 --verify "$pin"
```

El único archivo de salida es `$L/ba12-rc47ma1s1.json`, privado, sin
sobrescritura. Sólo categorías cerradas, recuentos y procedencia, sin
textos, nombres de voz, ID de onda ni audio. Exigir el cierre de cada
partición y reproducción byte a byte, incluidos los sellos de las fuentes.
Una discrepancia invalida la medición completa.
