use serde_json::{Value, json};
use vf_harness_proto::events::PluginViewPatch;
use vf_harness_proto::view::{ButtonVariant, FooterDetail, OpenTarget, SectionEmphasis, SurfaceStyle, ViewNode, ViewSpec, validate_view_spec};

fn spec(wire: Value) -> ViewSpec {
    let spec: ViewSpec = serde_json::from_value(wire).unwrap();
    assert_eq!(serde_json::from_value::<ViewSpec>(serde_json::to_value(&spec).unwrap()).unwrap(), spec);
    spec
}

fn button() -> Value {
    json!({"kind":"button","label":"Open","action":{"kind":"set_local","key":"selection"}})
}

#[test]
fn legacy_view_defaults_and_task_patch_absence_round_trip() {
    let spec = spec(json!({
        "sections":[{"kind":"section","actions":[button()]}],
        "footer":{"summary":"Ready","detail":"{count} tracks","primary":button()}
    }));
    validate_view_spec(&spec).unwrap();
    assert!(matches!(&spec.sections[0], ViewNode::Section {
        open: true, lead: None, emphasis: SectionEmphasis::Group, surface: SurfaceStyle::Plain, actions, ..
    } if matches!(&actions[0], ViewNode::Button { variant: ButtonVariant::Secondary, icon: None, disabled: None, .. })));
    let encoded = serde_json::to_value(&spec).unwrap();
    let section = &encoded["sections"][0];
    for field in ["open", "emphasis", "surface"] {
        assert!(section.get(field).is_none(), "{field}");
    }
    assert!(section["actions"][0].get("variant").is_none());
    assert!(matches!(spec.footer.unwrap().detail, Some(FooterDetail::Text(_))));
    let target: OpenTarget = serde_json::from_value(json!({"kind":"node","id":"7"})).unwrap();
    assert_eq!(target, OpenTarget::Node { id: "7".into(), session: None, branch: None });

    let viewer: OpenTarget = serde_json::from_value(json!({"kind":"viewer","hashes":"$doc.hashes"})).unwrap();
    assert_eq!(serde_json::to_value(viewer).unwrap(), json!({"kind":"viewer","hashes":"$doc.hashes"}));

    let patch: PluginViewPatch = serde_json::from_value(json!({"plugin_id":"example"})).unwrap();
    assert!(patch.active_tasks.is_none());
    assert!(serde_json::to_value(&patch).unwrap().get("active_tasks").is_none());
    let clear = PluginViewPatch { active_tasks: Some(vec![]), ..patch };
    assert_eq!(serde_json::to_value(clear).unwrap()["active_tasks"], json!([]));
}

#[test]
fn validates_view_fields_at_their_binding_and_control_sites() {
    let action = json!({"kind":"set_local","key":"selection"});
    let original = json!({
        "sections":[
            {"kind":"section","emphasis":"title","surface":"card",
             "lead":{"kind":"choice","value":"$local.selection","options":[{"value":"all","label":"All"}],"on_change":action},
             "actions":[{"kind":"input","value":"$local.query","when":"$doc.search","on_submit":action}],
             "children":[{"kind":"list","source":"$doc.rows","surface":"card","group_by":"$item.group","group_meta":"$item.meta",
                 "templates":[{"kind":"text","value":"$item.description"},
                     {"kind":"item","title":"{$item.name}","selected":"$item.selected","aspect":"3:2",
                      "modified":"$item.changed","on_reset":action,
                      "action":{"kind":"open","target":{"kind":"node","id":"{$item.id}","session":"{$item.session}","branch":"main"}}}]}]},
            {"kind":"section","collapsible":true,"open":false},
            {"kind":"section","lead":button()},
        ],
        "footer":{"summary":"Ready","detail":["{$doc.count}","Draft","Pending","Visible"],
            "primary":{"kind":"button","label":"Open","variant":"primary","icon":"image","disabled":"!$doc.ready",
                "action":{"kind":"open","target":{"kind":"viewer","hashes":"$doc.hashes","labels":"$doc.labels","index":"0","compare":true}}},
            "secondary":[{"kind":"button","label":"Close","variant":"ghost","action":action}]}
    });
    let parsed = spec(original.clone());
    validate_view_spec(&parsed).unwrap();
    let ViewNode::Section { actions, .. } = &parsed.sections[0] else { panic!("expected section") };
    assert_eq!(actions[0].when(), Some("$doc.search"));

    for (pointer, bad, expected) in [
        ("/sections/0/collapsible", json!(true), "/sections/0/emphasis"),
        ("/sections/1/collapsible", json!(false), "/sections/1/open"),
        ("/sections/2/collapsible", json!(true), "/sections/2/lead"),
        ("/sections/2/lead", json!({"kind":"input","value":"null","on_submit":action}), "/sections/2/lead"),
        ("/sections/0/actions/0/when", json!("("), "/sections/0/actions/0/when"),
        ("/sections/0/children/0/group_meta", json!("("), "/sections/0/children/0/group_meta"),
        ("/sections/0/children/0/layout", json!("tiles"), "/sections/0/children/0/templates/0"),
        ("/sections/0/children/0/templates/1/selected", json!("("), "/sections/0/children/0/templates/1/selected"),
        ("/sections/0/children/0/templates/1/modified", json!("("), "/sections/0/children/0/templates/1/modified"),
        ("/sections/0/children/0/templates/1/on_reset", json!({"kind":"run","tool":"t","summary":"Reset","args":{}}),
            "/sections/0/children/0/templates/1/on_reset"),
        ("/footer/primary/action", Value::Null, "/footer/primary/action"),
        ("/sections/0/children/0/templates/1/aspect", json!("$item.aspect"), "/sections/0/children/0/templates/1/aspect"),
        ("/sections/0/children/0/templates/1/aspect", json!("1:0"), "/sections/0/children/0/templates/1/aspect"),
        ("/sections/0/children/0/templates/1/action/target/id", json!("{("), "/sections/0/children/0/templates/1/action/target/id"),
        ("/sections/0/children/0/templates/1/action/target/session", json!("{("), "/sections/0/children/0/templates/1/action/target/session"),
        ("/sections/0/children/0/templates/1/action/target/branch", json!("{("), "/sections/0/children/0/templates/1/action/target/branch"),
        ("/footer/detail", json!([]), "/footer/detail"),
        ("/footer/detail", json!(["1","2","3","4","5"]), "/footer/detail"),
        ("/footer/detail/2", json!("{("), "/footer/detail/2"),
        ("/footer/primary/icon", json!(""), "/footer/primary/icon"),
        ("/footer/primary/icon", json!("template:icon"), "/footer/primary/icon"),
        ("/footer/primary/disabled", json!("("), "/footer/primary/disabled"),
        ("/footer/primary/action/target/hashes", json!("("), "/footer/primary/action/target/hashes"),
        ("/footer/primary/action/target/labels", json!("("), "/footer/primary/action/target/labels"),
        ("/footer/primary/action/target/index", json!("("), "/footer/primary/action/target/index"),
        ("/footer/secondary/0/primary", json!(true), "/footer/secondary/0/variant"),
        ("/footer/secondary/0", json!({"kind":"button","label":"Send","primary":true,"action":action}), "/footer/secondary/0/primary"),
    ] {
        let mut wire = original.clone();
        // Some fields are absent in the valid fixture, so update their parent object.
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        let parent = wire.pointer_mut(parent).unwrap();
        if let Some(items) = parent.as_array_mut() { items[key.parse::<usize>().unwrap()] = bad; }
        else { parent[key] = bad; }
        assert_eq!(validate_view_spec(&spec(wire)).unwrap_err().pointer, expected);
    }

    let mut wide = original.clone();
    wide["footer"]["secondary"] = json!([{"kind":"choice","value":"$local.mode",
        "options":[{"value":"a","label":"A"},{"value":"b","label":"B"}],"on_change":action}]);
    wide["footer"]["detail_items"] = json!(vec![json!({"text":"Item","action":action}); 6]);
    validate_view_spec(&spec(wide.clone())).unwrap();
    wide["footer"]["detail_items"] = json!(vec![json!({"text":"Item"}); 7]);
    assert_eq!(validate_view_spec(&spec(wide)).unwrap_err().pointer, "/footer/detail_items");

    let mut menu = original.clone();
    menu["footer"]["secondary"][0] = json!({"kind":"button","label":"More","icon":"more","menu_actions":[{"label":"Close","action":action}]});
    menu["sections"][2]["lead"] = json!({"kind":"picker","selected_label":"+ Add","query":{"tool":"read"},"on_select":action,"trigger":"button"});
    let menu = spec(menu);
    validate_view_spec(&menu).unwrap();
    let wire = serde_json::to_value(&menu).unwrap();
    assert!(wire["footer"]["secondary"][0].get("action").is_none());
    assert_eq!(wire["sections"][2]["lead"]["trigger"], "button");

    let mut missing_label = original;
    missing_label["footer"]["primary"].as_object_mut().unwrap().remove("label");
    assert!(serde_json::from_value::<ViewSpec>(missing_label).is_err());
}

#[test]
fn section_leads_count_toward_the_node_limit() {
    let section = json!({"kind":"section","lead":button()});
    let mut wire = json!({"sections":vec![section.clone(); 1000]});
    validate_view_spec(&spec(wire.clone())).unwrap();
    wire["sections"][999]["actions"] = json!([button()]);
    assert_eq!(validate_view_spec(&spec(wire)).unwrap_err().pointer, "/sections/999/actions/0");
}

#[test]
fn form_controls_round_trip_and_reject_unknown_fields() {
    let action = json!({"kind":"set_local","key":"selection","value":"$local.value"});
    let entry = json!({"label":"All","action":action});
    let tags = json!({"kind":"tag_group","mode":"toggle","value":"$local.selection","options_source":"$doc.options",
        "on_change":action,"group_action":entry});
    let field = json!({"kind":"field","label":"Levels","locked":"true","muted":"false","origin":"Preset","status_text":"Ready",
        "menu_actions":[entry],"control":{"kind":"number","value":"0","inline":true,"marks":"$doc.marks","on_change":action}});
    let item = json!({"kind":"item","title":"Settings","notice":{"tone":"info","text":"Saved"},"menu_actions":[entry]});
    let mut split = button();
    split["menu_actions"] = json!([entry]);
    let mut invalid = json!({"sections":[{"kind":"section","actions":[split],"children":[tags,field,item]}]});
    validate_view_spec(&spec(invalid.clone())).unwrap();
    invalid["sections"][0]["children"][0]["group_action"]["unexpected"] = json!(true);
    assert!(serde_json::from_value::<ViewSpec>(invalid).is_err());
}
