//! Draws every neuron and head as one batch of glowing points with WebGL2.

use js_sys::Float32Array;
use synapse_core::Area;
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as Gl, WebGlBuffer, WebGlProgram,
    WebGlUniformLocation,
};

use crate::geometry::{Layout, View};
use crate::theme;

const VERTEX: &str = "#version 300 es
in vec3 place; in vec3 color; in float light; in float quiet;
uniform mat3 rotation; uniform vec3 scale;
// Less than 1 when there are many points, so that they do not run together.
uniform float space;
// The heads come after the units, and have a space of their own.
uniform int units; uniform float headSpace;
// Set while showing pushes: a negative light is then a push away.
uniform bool pushes; uniform vec3 toward; uniform vec3 away;
out vec4 shade;
void main() {
  float strength = abs(light);
  bool unit = gl_VertexID < units;
  float room = unit ? space : headSpace;
  // Among very many units, one that fires still has to stand out.
  float flash = strength * (unit ? sqrt(space) : headSpace);
  bool pushing = pushes && strength > .02;
  vec3 base = pushing ? (light < 0. ? away : toward) : color;
  vec3 at = rotation * place;
  float closer = 1. / (1. - at.z * .24);
  gl_Position = vec4(at.xy * scale.xy * closer, 0., 1.);
  gl_PointSize = scale.z * closer * (pushing ? 6. * room + 20. * flash : quiet > .5 ? 2.4 * room + 15. * flash : 2.1 * room + 17. * flash);
  float depth = .55 + .45 * smoothstep(-1.2, 1.2, at.z);
  vec3 lit = mix(base, vec3(1.), strength * strength * (pushes ? .1 : .35));
  shade = vec4(lit * (pushing ? .5 * room + .9 * flash : pushes ? .1 * room : quiet > .5 ? .14 * room + .6 * flash : .34 * room + 1.1 * flash) * depth, strength);
}";

const FRAGMENT: &str = "#version 300 es
precision mediump float;
in vec4 shade;
out vec4 color;
void main() {
  float r = length(gl_PointCoord - .5) * 2.;
  if (r > 1.) discard;
  float halo = .5 * pow(1. - r, 2.2), core = smoothstep(.3, .12, r);
  color = vec4(shade.rgb * mix(1., halo + core, min(1., shade.a * 6.)), 1.);
}";

pub struct Renderer {
    gl: Gl,
    canvas: HtmlCanvasElement,
    rotation: Option<WebGlUniformLocation>,
    scale: Option<WebGlUniformLocation>,
    pushes: Option<WebGlUniformLocation>,
    light: WebGlBuffer,
    /// Reused for every upload, so that drawing allocates nothing.
    upload: Float32Array,
}

impl Renderer {
    /// `None` if the browser has no WebGL2.
    pub fn new(canvas: &HtmlCanvasElement, map: &Layout, places: &[[f32; 3]]) -> Option<Self> {
        let options = js_sys::Object::new();
        for key in ["antialias", "alpha"] {
            js_sys::Reflect::set(&options, &key.into(), &JsValue::FALSE).ok()?;
        }
        let gl: Gl = canvas
            .get_context_with_context_options("webgl2", &options)
            .ok()??
            .dyn_into()
            .ok()?;
        let program = link(&gl)?;
        gl.use_program(Some(&program));

        let points = map.shape.points();
        let colors: Vec<f32> = (0..points)
            .flat_map(|i| match map.area.get(i) {
                Some(&area) => theme::rgb(theme::area_color(area)),
                None => [0.95, 0.93, 0.94], // heads
            })
            .collect();
        // The General core stays quieter, so that the areas stand out.
        let quiet: Vec<f32> = (0..points)
            .map(|i| f32::from(u8::from(map.area.get(i) == Some(&Area::General))))
            .collect();
        let attribute = |name, values: &[f32], size, usage| {
            let buffer = gl.create_buffer()?;
            gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&buffer));
            let values = Float32Array::from(values);
            gl.buffer_data_with_array_buffer_view(Gl::ARRAY_BUFFER, &values, usage);
            let location = u32::try_from(gl.get_attrib_location(&program, name)).ok()?;
            gl.enable_vertex_attrib_array(location);
            gl.vertex_attrib_pointer_with_i32(location, size, Gl::FLOAT, false, 0, 0);
            Some(buffer)
        };
        attribute("quiet", &quiet, 1, Gl::STATIC_DRAW)?;
        attribute("place", places.as_flattened(), 3, Gl::STATIC_DRAW)?;
        attribute("color", &colors, 3, Gl::STATIC_DRAW)?;
        let light = attribute("light", &vec![0.0; points], 1, Gl::DYNAMIC_DRAW)?;

        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::ONE, Gl::ONE);
        let [r, g, b] = theme::rgb(theme::BACKGROUND);
        gl.clear_color(r, g, b, 1.0);
        for (name, color) in [("toward", theme::TOWARD), ("away", theme::AWAY)] {
            let [r, g, b] = theme::rgb(color);
            gl.uniform3f(gl.get_uniform_location(&program, name).as_ref(), r, g, b);
        }
        // The look was made for 46,080 units and 270 heads.
        let units = map.shape.all_units();
        let heads = points.saturating_sub(units);
        let find = |name| gl.get_uniform_location(&program, name);
        gl.uniform1i(find("units").as_ref(), units as i32);
        for (name, usual, count) in [("space", 46_080.0, units), ("headSpace", 270.0, heads)] {
            let space = (usual / count.max(1) as f32).sqrt().clamp(0.4, 1.5);
            gl.uniform1f(find(name).as_ref(), space);
        }
        Some(Self {
            pushes: gl.get_uniform_location(&program, "pushes"),
            rotation: gl.get_uniform_location(&program, "rotation"),
            scale: gl.get_uniform_location(&program, "scale"),
            canvas: canvas.clone(),
            gl,
            light,
            upload: Float32Array::new_with_length(points as u32),
        })
    }

    /// With `pushes`, negative light means a push away from the word.
    pub fn draw(&self, view: &View, light: &[f32], pushes: bool) {
        let Self { gl, canvas, .. } = self;
        let (width, height) = (canvas.width(), canvas.height());
        gl.viewport(0, 0, width as i32, height as i32);
        gl.clear(Gl::COLOR_BUFFER_BIT);
        // The shader wants columns.
        let rows = view.rotation;
        let columns: [f32; 9] = std::array::from_fn(|i| rows[i % 3][i / 3] as f32);
        gl.uniform_matrix3fv_with_f32_array(self.rotation.as_ref(), false, &columns);
        gl.uniform3f(
            self.scale.as_ref(),
            (2.0 * view.scale / view.width) as f32,
            (2.0 * view.scale / view.height) as f32,
            // Dots grow with the map, or a large one would look thin.
            (f64::from(width) / view.width * (view.scale / 165.0).max(1.0)) as f32,
        );
        gl.uniform1i(self.pushes.as_ref(), i32::from(pushes));
        self.upload.copy_from(light);
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&self.light));
        gl.buffer_sub_data_with_i32_and_array_buffer_view(Gl::ARRAY_BUFFER, 0, &self.upload);
        gl.draw_arrays(Gl::POINTS, 0, self.upload.length() as i32);
    }
}

fn link(gl: &Gl) -> Option<WebGlProgram> {
    let program = gl.create_program()?;
    for (kind, source) in [(Gl::VERTEX_SHADER, VERTEX), (Gl::FRAGMENT_SHADER, FRAGMENT)] {
        let shader = gl.create_shader(kind)?;
        gl.shader_source(&shader, source);
        gl.compile_shader(&shader);
        gl.attach_shader(&program, &shader);
    }
    gl.link_program(&program);
    let linked = gl.get_program_parameter(&program, Gl::LINK_STATUS);
    linked.is_truthy().then_some(program)
}
