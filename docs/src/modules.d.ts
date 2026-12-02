// what Parcel bundles beside the code: stylesheets for their effect, and any
// file as its URL (`url:`), served as it is
declare module "*.css";
declare module "*.scss";
declare module "url:*" {
  const url: string;
  export default url;
}
