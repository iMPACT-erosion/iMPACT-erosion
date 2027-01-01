"""Shared clickable maps for sampling, interpolation and field evidence."""
import streamlit as st

viewer = st.components.v2.component("impact_field_points",
    html="""<div class="field"><img alt="Field locations on the orchard map. Use the controls below for keyboard selection."></div>
            <div class="bar"></div><div class="scale"><span></span><b></b><span></span></div>
            <div class="note"></div>""",
    css=""".field {position:relative;max-width:620px;margin:12px auto;cursor:crosshair}
    img {width:100%;display:block;image-rendering:pixelated}
    .field i {position:absolute;transform:translate(-50%,-50%);width:9px;height:9px;
       pointer-events:none;background:#132c46;border:1.5px solid white;border-radius:50%}
    .field i.active {outline:3px solid #f84871;outline-offset:1px;z-index:1}
    .bar,.scale {max-width:460px;margin:6px auto;font-size:13px}
    .bar {height:10px;border-radius:4px}.scale {display:flex;justify-content:space-between}
    .note {min-height:1.6em;text-align:center;font-size:14px}""",
    js="""export default function({parentElement:root,data:d,setTriggerValue}){
      const find=s=>root.querySelector(s), img=find('img'), field=find('.field'), note=find('.note');
      if(d.cell!==undefined){
        const marker=document.createElement('i');
        marker.className='active';
        marker.style.left=100*(d.cell%d.width+.5)/d.width+'%';
        marker.style.top=100*(Math.floor(d.cell/d.width)+.5)/d.height+'%';
        marker.style.background='transparent';
        marker.style.width=marker.style.height='13px';
        field.querySelectorAll('i').forEach(el=>el.remove());
        field.append(marker);
      }
      img.src=d.png;img.draggable=false;img.style.aspectRatio=d.width+'/'+d.height;
      if(d.cell===undefined)field.querySelectorAll('i').forEach(el=>el.remove());
      d.x.forEach((x,i)=>{
        const dot=document.createElement('i');
        dot.style.left=100*(x+.5)/d.width+'%';dot.style.top=100*(d.y[i]+.5)/d.height+'%';
        if(d.dotColors)dot.style.background=d.dotColors[i];
        if(i===d.focus)dot.className='active';
        field.append(dot);
      });
      find('.bar').style.background='linear-gradient(to right,'+d.colors.join(',')+')';
      find('.scale span').textContent=d.lo;find('.scale b').textContent=d.units;
      find('.scale span:last-child').textContent=d.hi;
      function nearest(e){
        const r=img.getBoundingClientRect();
        const x=Math.floor((e.clientX-r.left)*d.width/r.width),y=Math.floor((e.clientY-r.top)*d.height/r.height);
        const value=x>=0&&x<d.width?d.values[y*d.width+x]:undefined;
        if(value===undefined){note.textContent='Choose a coloured cell.';return}
        if(d.cell!==undefined){
          note.textContent='Row '+y+' · column '+x+' · '+value+' '+d.units;
          return y*d.width+x;
        }
        let best=Infinity, id=0;
        d.x.forEach((cx,i)=>{const dist=(x-cx)**2+(y-d.y[i])**2;if(dist<best){best=dist;id=i}});
        const label=d.labels?d.labels[id]:'S'+String(id+1).padStart(3,'0');
        note.textContent=value+' '+d.units+' · nearest '+label;
        return id;
      }
      img.onpointermove=nearest;
      img.onclick=e=>{const i=nearest(e);if(i!==undefined)setTriggerValue('picked',i)};
      return ()=>{img.onpointermove=null;img.onclick=null};
    }""")
