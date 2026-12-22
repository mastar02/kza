# WT190. Recorrido adaptado con la captura de 2.5.68

Protocolo de regresión sintética del 21 de diciembre de 2026. Se conserva
el procedimiento de [WT136](ADAPTED_JOURNEY.md) y se fija una segunda
pareja de checkout y binario. El original de LP134 sigue ligado a su
documento. No se mezclan capturas, respuestas, motores ni huellas entre
ambos recorridos.

## Hipótesis

Las seis referencias F02 de BA1 no consiguieron apagar la luz en FJ2 con
la candidata 2.5.68. En cuatro casos hubo una publicación, tres sin nombre
inicial y una con desacuerdo entre lectores. En VD54 el resultado de los
cuatro literales fue diferente. Repetir BA1 con los pesos de español sobre
el circuito completo para distinguir el efecto del lector, incluidos sus
propios tiempos, segundas consultas y valores de confianza. Un modelo no
puede recuperar por esta vía lo que la captura no entregó.

## Contraste

- Únicamente el ejecutable de laboratorio de 2.5.68 del registro de PJ87.
  Git `8733d94b10ed843a4ac43f19be375b5f7f79bd44`.
  SHA-256 `afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d`.
  Misma prueba sintética, control de permisos, detector, captura, simulador
  y banco que la ejecución original. No se accede a Home Assistant,
  micrófonos, historial ni panel. No hay salida de audio.
- Usar los mismos motores, componentes y comprobaciones de WT136. No
  trasladar puntuaciones ni latencias entre ellos. Comprobar primero
  el cableado en cada brazo. Repetir las 80 referencias en ambos órdenes,
  comenzando por base, WLA2 y WLA1, e invertir el orden de los motores en
  la vuelta. Para cada lector viable ampliar a los lotes de 80 y 62 variantes.
  Separar los 982 controles en sus trece lotes. Nunca sumar las dos
  pasadas como nuevos ejemplos.
- En el lector `adapted_journey`, usar el árbol del binario registrado para
  elegir el protocolo, verificar sus dos huellas y rechazar todo otro par.
  Mantener los formatos de WT136. Usar etiquetas distintas, con prefijo
  `p68-`, para las carpetas de captura y los resultados de `adapted_pair`.
  Revalidar cada recepción con el mismo árbol consumidor antes de puntuar.
  Para comparar con el lector original usar la referencia FJ2 de 2.5.68
  del mismo banco, orden y condiciones.
- Mostrar por separado el original frente a base y base frente a cada
  adaptación. Informar intentos, efectos, confirmaciones, cobertura
  completa, nombre y valores, WER condicional, tiempos y relecturas,
  riesgos, pérdidas y ganancias. Desglosar F02 literal, variantes,
  destinos, otras acciones y controles por separado. No elegir la mejor
  repetición. Conservar cualquier discrepancia entre órdenes y cualquier
  veto del evaluador.
- Sólo ampliar a controles si mejora la regresión de pedidos sin los
  impedimentos de WT136. Las pruebas de ajuste y esta regresión ya son
  conocidas. Un hallazgo adverso, evidencia de corte en una acción,
  divergencia de repetición o resultado incompleto impide promover un
  lector. Ningún resultado de este experimento autoriza producción.
