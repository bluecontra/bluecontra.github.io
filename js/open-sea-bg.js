import { mountOpenSea } from './open-sea.js';

var host = document.getElementById('sea-bg');
if (host) {
  mountOpenSea(host, {
    style: 'mosaic',
    theme: 'light',
    colour: true,
    cell: 10,
    zoomOut: 1.3,
    atOnce: 2,
    speed: 0.7,
    surface: true,
    grid: true,
    controls: false,
    persist: 'open-sea:homepage',
    species: [
      'blacktip',
      'nurse',
      'dolphin',
      'turtle',
      'manta',
      'stingray',
      'eagleray',
      'jacks'
    ]
  });
}
