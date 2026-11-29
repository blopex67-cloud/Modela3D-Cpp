# Modela3D Lua

Editor 3D móvil en Lua con Defold. Incluye cubo, esfera y cilindro con superficies sombreadas, vista panorámica en pantalla completa, órbita táctil, gizmo de mover/girar/escalar por ejes, paneles con etiquetas y guardado local de escena.

## APK Android

El workflow de GitHub Actions compila un APK debug arm64 al actualizar `main` y actualiza la descarga de la versión `apk-latest`.

## Alcance y validación

La geometría visible es un renderizado facetado de primitivas; todavía no importa ni exporta formatos 3D ni permite editar vértices individuales. La compilación de la APK no sustituye una prueba táctil/visual en un teléfono físico. La escena se guarda en el almacenamiento local de la app.
