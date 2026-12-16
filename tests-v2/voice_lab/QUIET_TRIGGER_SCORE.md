# QD10-S · Activaciones tras un período de nivel bajo

## Prerregistro del contraste del 16 de diciembre de 2026

**Estado** `proposed`. Datos exclusivamente sintéticos, fuera de servicio.
Cambiar la duración de una activación sin voz perdió pedidos en LP6.
Reutilizar su contexto en QD9 añadió admisiones sin más aciertos. Ahora
se evalúa si evita interferencia retirar al consumidor un cruce que
ya llega tras 26 cuadros consecutivos de VAD y RMS bajos. Protocolo
de captura QD10-A en `51f59a4c`. No se reanuda una captura, no se
mezclan señales y no se toca la inferencia. El ensayo no modifica el
código de producción.

Mantener las 612 señales de QD7 en el mismo orden, 136.683 cuadros,
con manifest y actividad congelados por `quiet_reads`. El contraste
es retrospectivo. Las 204 celdas, incluidas cuatro sin sufijo, comparten
voces y plantillas. Los tonos se eligieron porque produjeron un cruce.
No se estima frecuencia de activación doméstica. No abrir otras reservas.

1. Pasar A sin supresión y B con el filtro en el mismo ejecutable. Usar
   sólo la cabeza primaria a 0,40. Dos inferencias completas en orden
   idéntico, sin reutilizar puntuaciones. Exigir igualdad de las señales,
   del VAD y de toda la traza bruta de ambas cabezas disponibles. No
   comparar tiempos como si fueran puntuaciones.
2. Recalcular por cuadro el contador de nivel bajo con los límites f32
   de QD3. Un VAD de 0,20 corta la racha y un RMS de 0,004 no la corta.
   El cuadro 26 es el primero elegible. Comprobar cada contador de B y el
   SHA-256 externo del archivo auxiliar completo. Exigir para cada entrega
   de B una puntuación todavía válida dentro del intervalo. En filas sin
   cruces afectados, exigir igualdad de la decisión y el PCM. Conservar
   casos con datos repetidos y verificar cada identificador.
3. Por brazo de señal (tono, frecuencia desplazada, fondo) y clase de
   sufijo medir cuadros, cruces, supresiones, inicios, falta de habla,
   entregas, integridad, primer recorte listo, cortes sin marcar y
   múltiples entregas. Contar diferencias por identificador, separando
   mejoras de pérdidas. Desglosar los 20 apagados locales por brazo.
4. Aplicar `quiet_reads.py` y `quiet_report.py` sobre A y B, con
   las tres propuestas del doble del modelo por separado. Conservar las
   ausencias y comparar al primer intento contra la misma casa simulada,
   el mismo estado y los mismos parámetros.

Exigir menos aperturas sin voz y más primeros aciertos íntegros con tono,
sin pérdidas de aciertos o de primeros recortes íntegros, sin nuevas
exposiciones de controles o llamadas al modelo, sin más cortes tardíos
sin aviso, duplicados o efectos imprevistos en ningún brazo ni perfil.
Una mejora de cobertura sin ganancia funcional no justifica usar el
cambio. Un veto invalida la propuesta aunque el saldo sea positivo.
Con un fallo de integridad no usar resultados parciales. Un resultado
favorable sólo permite otra prueba con voces tenues y ruido no tonal.

## Reproducción

Para cada directorio de brazo, exigir las cuatro entradas de
`quiet_reads.inventory` en el orden original de QD7. Los dos brazos
deben citar el mismo productor limpio. B incluye además el archivo
auxiliar de QD10-A. Verificar su suma por separado. El identificador
de informe es nuevo en cada ensayo.

```sh
args=(--arm a rc45qd10r1 "$PRODUCER" "$LEFT"
      --arm b rc45qd10r2 "$PRODUCER" "$RIGHT")
cmd=(python -B tests-v2/voice_lab/quiet_trigger_score.py "$L"
     "$L/qd10s-example.json" "${args[@]}" --side "$SIDE")
pin=$("${cmd[@]}") && "${cmd[@]}" --verify "$pin"
```

La salida de captura sólo mide la entrega. `capture_vetoes` conserva
los vetos de esa etapa incluso si un error posterior anula un efecto.
Pasar las mismas columnas `--arm` a [la lectura](QUIET_READS.md) y
[el simulador](QUIET_DECISIONS.md). Contrastar los resultados por
identificador antes de atribuir una ventaja a la hipótesis.
