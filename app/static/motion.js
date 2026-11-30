(()=>{
  const reduced=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const finePointer=window.matchMedia('(pointer: fine)').matches;
  document.body.classList.add('motion-enabled');

  const progress=document.querySelector('#pageScrollProgress i');
  let scrollFrame=0;
  const paintScroll=()=>{
    scrollFrame=0;
    if(!progress)return;
    const range=document.documentElement.scrollHeight-window.innerHeight;
    const ratio=range>0?Math.min(1,Math.max(0,window.scrollY/range)):0;
    progress.style.transform=`scaleX(${ratio})`;
  };
  const scheduleScroll=()=>{if(!scrollFrame)scrollFrame=requestAnimationFrame(paintScroll)};
  window.addEventListener('scroll',scheduleScroll,{passive:true});
  window.addEventListener('resize',scheduleScroll,{passive:true});
  paintScroll();

  const revealTargets=[...document.querySelectorAll('[data-reveal],.trust-panel,.analysis-quality,.performance-card,#report-scorecard,#report-coaching>*,#report-training>*,.replay-callout,.fighter-comparison,.tactical-performance,.outcome-evidence,.simple-rounds')];
  document.querySelectorAll('[data-motion-sequence]').forEach(sequence=>{
    // Not dialogs: a pop-up never scrolls into view, so it stayed at opacity 0
    // and, opened as a modal, froze every button on the report (2026-10-13).
    [...sequence.children].filter(element=>element.tagName!=='DIALOG').forEach((element,index)=>{
      element.dataset.motionSequenceItem='true';
      element.style.setProperty('--wiq-reveal-order',String(Math.min(index,4)));
      revealTargets.push(element);
    });
  });
  revealTargets.forEach((element,index)=>{
    element.classList.add('wiq-reveal');
    if(!element.style.getPropertyValue('--wiq-reveal-order'))element.style.setProperty('--wiq-reveal-order',String(index%4));
  });
  // Hidden content is only ever hidden by this script, and shown again if
  // anything here fails: a page must never stay at opacity 0.
  const revealAll=()=>revealTargets.forEach(element=>element.classList.add('is-visible'));
  if(reduced||!('IntersectionObserver'in window)){
    revealAll();
  }else{
    try{
      const revealObserver=new IntersectionObserver(entries=>entries.forEach(entry=>{
        if(!entry.isIntersecting)return;
        entry.target.classList.add('is-visible');
        revealObserver.unobserve(entry.target);
      }),{rootMargin:'0px 0px -6% 0px',threshold:.06});
      revealTargets.forEach(element=>revealObserver.observe(element));
    }catch(error){revealAll()}
  }

  const parseStat=element=>{
    if(element.children.length)return null;
    const text=element.textContent.trim();
    const match=text.match(/^(-?\d+(?:\.\d+)?)(%|s)?$/);
    if(!match)return null;
    return{value:Number(match[1]),suffix:match[2]||'',decimals:(match[1].split('.')[1]||'').length};
  };
  const countTo=(element,nextValue,options={})=>{
    if(!element)return;
    const target=Number(nextValue);
    if(!Number.isFinite(target))return;
    const suffix=options.suffix??'';
    const decimals=Number.isInteger(options.decimals)?options.decimals:0;
    const currentValue=Number(element.dataset.wiqValue);
    const parsedCurrent=parseStat(element)?.value;
    const from=Number.isFinite(options.from)?Number(options.from):(Number.isFinite(currentValue)?currentValue:(Number.isFinite(parsedCurrent)?parsedCurrent:target));
    const changed=from!==target;
    element.dataset.wiqValue=String(target);
    element.dataset.wiqAnimation=String(Number(element.dataset.wiqAnimation||0)+1);
    const animation=element.dataset.wiqAnimation;
    const finish=()=>{element.textContent=target.toFixed(decimals)+suffix;if(options.impact&&changed&&!reduced){const surface=element.closest('.metric,.performance-stat,.live-stat-grid>div');if(surface){surface.classList.remove('is-stat-impact');requestAnimationFrame(()=>surface.classList.add('is-stat-impact'))}}};
    if(reduced||!changed){finish();return;}
    const start=performance.now(),duration=Math.max(160,Math.min(650,Number(options.duration)||420));
    const tick=now=>{
      if(element.dataset.wiqAnimation!==animation)return;
      const t=Math.min(1,(now-start)/duration),eased=1-Math.pow(1-t,3);
      element.textContent=(from+(target-from)*eased).toFixed(decimals)+suffix;
      if(t<1)requestAnimationFrame(tick);else finish();
    };
    requestAnimationFrame(tick);
  };
  const animateStat=element=>{
    const stat=parseStat(element);
    if(!stat||element.dataset.wiqCounted)return;
    element.dataset.wiqCounted='true';
    countTo(element,stat.value,{from:0,suffix:stat.suffix,decimals:stat.decimals,duration:900,impact:true});
  };
  const statTargets=[...document.querySelectorAll('body[data-page=result] [data-count-up],body[data-page=result] .analysis-quality-grid strong,body[data-page=result] .performance-stat>strong,body[data-page=result] .metric .value,body[data-page=result] .score,body[data-page=result] #report-scorecard tbody td:nth-child(2),body[data-page=result] #report-scorecard tbody td:nth-child(3),body[data-page=dashboard] .metric .value')];
  if('IntersectionObserver'in window&&!reduced){
    const statObserver=new IntersectionObserver(entries=>entries.forEach(entry=>{
      if(!entry.isIntersecting)return;
      animateStat(entry.target);statObserver.unobserve(entry.target);
    }),{threshold:.35});
    statTargets.forEach(element=>statObserver.observe(element));
  }else{
    statTargets.forEach(animateStat);
  }

  const primaryActions=[...document.querySelectorAll('[data-motion-primary]')];
  primaryActions.forEach(element=>element.classList.add('wiq-primary-motion'));
  if(!reduced&&finePointer){
    primaryActions.forEach(element=>{
      element.addEventListener('pointermove',event=>{
        const box=element.getBoundingClientRect();
        const x=Math.max(-4,Math.min(4,(event.clientX-(box.left+box.width/2))*.075));
        const y=Math.max(-3,Math.min(3,(event.clientY-(box.top+box.height/2))*.075));
        element.style.setProperty('--wiq-magnet-x',`${x.toFixed(2)}px`);
        element.style.setProperty('--wiq-magnet-y',`${y.toFixed(2)}px`);
        element.style.setProperty('--wiq-glare-x',`${Math.max(0,Math.min(100,(event.clientX-box.left)/box.width*100)).toFixed(1)}%`);
      });
      element.addEventListener('pointerleave',()=>{
        element.style.setProperty('--wiq-magnet-x','0px');
        element.style.setProperty('--wiq-magnet-y','0px');
      });
    });
  }

  const reportLinks=[...document.querySelectorAll('.report-path a[href^="#"]')];
  if(reportLinks.length&&'IntersectionObserver'in window){
    const linkByTarget=new Map(reportLinks.map(link=>[link.getAttribute('href').slice(1),link]));
    const sectionObserver=new IntersectionObserver(entries=>entries.forEach(entry=>{
      if(!entry.isIntersecting)return;
      reportLinks.forEach(link=>link.removeAttribute('aria-current'));
      linkByTarget.get(entry.target.id)?.setAttribute('aria-current','true');
    }),{rootMargin:'-24% 0px -62% 0px',threshold:0});
    linkByTarget.forEach((link,id)=>{const section=document.getElementById(id);if(section)sectionObserver.observe(section)});
  }

  const impact=element=>{
    if(!element||reduced)return;
    element.classList.remove('selection-impact');
    requestAnimationFrame(()=>element.classList.add('selection-impact'));
  };
  // The menu highlight slides (interaction.css .nav-pill, 2026-11-24): it sits
  // on the current page's link, follows the pointer or keyboard across the
  // menu, and returns. Between pages the browser carries it over (its
  // view-transition-name), so it glides to the new page's link.
  const navlinks=document.querySelector('.navlinks');
  if(navlinks){
    const links=[...navlinks.querySelectorAll(':scope > a')];
    const pill=document.createElement('span');
    pill.className='nav-pill';pill.setAttribute('aria-hidden','true');
    navlinks.prepend(pill);navlinks.classList.add('has-pill');
    const current=()=>links.find(link=>link.getAttribute('aria-current')==='page');
    const moveTo=link=>{
      if(!link||!link.offsetWidth){pill.style.setProperty('--pill-o','0');return}
      pill.style.setProperty('--pill-x',`${link.offsetLeft}px`);pill.style.setProperty('--pill-y',`${link.offsetTop}px`);
      pill.style.setProperty('--pill-w',`${link.offsetWidth}px`);pill.style.setProperty('--pill-h',`${link.offsetHeight}px`);
      pill.style.setProperty('--pill-o','1');
    };
    const settle=()=>moveTo(current());
    // Placed without sliding in from the left on the first frame.
    pill.style.transition='none';settle();requestAnimationFrame(()=>requestAnimationFrame(()=>{pill.style.transition=''}));
    links.forEach(link=>{link.addEventListener('pointerenter',()=>moveTo(link));link.addEventListener('focus',()=>moveTo(link))});
    navlinks.addEventListener('pointerleave',settle);
    navlinks.addEventListener('focusout',event=>{if(!navlinks.contains(event.relatedTarget))settle()});
    window.addEventListener('resize',settle);window.addEventListener('load',settle);
    if(document.fonts&&document.fonts.ready)document.fonts.ready.then(settle);
  }

  window.WarriorIQMotion={impact,reduced,countTo};
})();

// Jump bars (.page-jump) on a phone scroll sideways, and nothing said so: the
// last links sat cut off past the edge (2026-11-30). data-more turns on a fade
// at the right edge while links are hidden there (corner.css).
(function () {
  var bars = document.querySelectorAll(".page-jump");
  if (!bars.length) return;
  function mark(bar) {
    var hidden = bar.scrollLeft + bar.clientWidth < bar.scrollWidth - 2;
    if (hidden) bar.setAttribute("data-more", ""); else bar.removeAttribute("data-more");
  }
  bars.forEach(function (bar) {
    mark(bar);
    bar.addEventListener("scroll", function () { mark(bar); }, { passive: true });
  });
  // Again once the page has run its own scripts: the report removes links to
  // sections it does not have, after this file has run.
  window.addEventListener("load", function () { bars.forEach(mark); });
  window.addEventListener("resize", function () { bars.forEach(mark); });
})();
