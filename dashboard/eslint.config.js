import js from "@eslint/js";
import hooks from "eslint-plugin-react-hooks";
import globals from "globals";
import ts from "typescript-eslint";

export default ts.config(
  { ignores: ["dist", "public", "playwright-report", "test-results"] },
  js.configs.recommended,
  ...ts.configs.strict,
  hooks.configs.flat.recommended,
  // In tests a missing value should simply fail the test.
  { files: ["tests/**", "e2e/**"], rules: { "@typescript-eslint/no-non-null-assertion": "off" } },
  { languageOptions: { globals: { ...globals.browser, ...globals.node } } },
);
