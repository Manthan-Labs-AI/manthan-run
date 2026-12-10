/**
 * Bun text imports (`import src from "./file.py" with { type: "text" }`) embed the file
 * contents as a string, so the compiled `manthan` binary carries the MLX server source.
 */
declare module "*.py" {
  const text: string;
  export default text;
}
