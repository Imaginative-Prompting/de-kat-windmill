// GLTFLoader shares BufferGeometry when primitives have identical accessors.
// Their source identity and material binding belong to the drawable association.
export function sourcePrimitive(parser,mesh){
  const association=parser.associations.get(mesh);
  const primitive=parser.json.meshes[association?.meshes]?.primitives[association?.primitives];
  const key=primitive?.extras?.openingPrimitive;
  if(typeof key!=="string" || !/^\d+\/\d+$/.test(key))throw Error("Opening mesh has no source primitive");
  return key;
}
